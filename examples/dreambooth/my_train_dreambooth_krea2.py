#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and

# /// script
# dependencies = [
#     "diffusers @ git+https://github.com/huggingface/diffusers.git",
#     "torch>=2.1.0",
#     "accelerate>=0.31.0",
#     "transformers>=4.41.2",
#     "ftfy",
#     "tensorboard",
#     "Jinja2",
#     "sentencepiece",
#     "torchvision",
#     "datasets",
# ]
# ///

import argparse
import copy
import itertools
import logging
import math
import os
import random
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import transformers
from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from huggingface_hub import create_repo, upload_folder
from huggingface_hub.utils import insecure_hashlib
from PIL import Image
from PIL.ImageOps import exif_transpose
from torch.utils.data import BatchSampler, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF
from tqdm.auto import tqdm
from transformers import AutoTokenizer, Qwen3VLModel

import diffusers
from diffusers import (
    AutoencoderKLQwenImage,
    FlowMatchEulerDiscreteScheduler,
    Krea2Pipeline,
    Krea2Transformer2DModel,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
    find_nearest_bucket,
    free_memory,
    generate_aspect_ratio_buckets,
    offload_models,
    parse_buckets_string,
)
from diffusers.utils import check_min_version, is_wandb_available
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from diffusers.utils.import_utils import is_torch_npu_available
from diffusers.utils.torch_utils import is_compiled_module


if is_wandb_available():
    import wandb

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.44.0.dev0")

logger = get_logger(__name__)

if is_torch_npu_available():
    torch.npu.config.allow_internal_format = False


def save_model_card(
    repo_id: str,
    images=None,
    base_model: str = None,
    instance_prompt=None,
    validation_prompt=None,
    repo_folder=None,
    train_text_encoder=False,
):
    widget_dict = []
    if images is not None:
        for i, image in enumerate(images):
            image.save(os.path.join(repo_folder, f"image_{i}.png"))
            widget_dict.append(
                {"text": validation_prompt if validation_prompt else " ", "output": {"url": f"image_{i}.png"}}
            )

    # A local training path is not a valid Hub model id (the Hub rejects it in card metadata), so fall back to
    # the canonical RAW id when given a local path.
    def _is_hub_id(s):
        return bool(s) and "/" in s and not os.path.exists(s)

    card_base_model = base_model if _is_hub_id(base_model) else "krea/Krea-2-Raw"

    model_description = f"""
# Krea 2 DreamBooth full fine-tune - {repo_id}

<Gallery />

## Model description

This is a full fine-tune of {card_base_model} trained with [DreamBooth](https://dreambooth.github.io/).
Every transformer weight was trained. Text encoder trained: {train_text_encoder}.

The base is Krea 2 RAW, which is not distilled, so this model is sampled with the RAW recipe (28 steps with
classifier-free guidance) rather than the 8-step Turbo recipe.

## Trigger words

You should use `{instance_prompt}` to trigger the image generation.

## Use it with the [🧨 diffusers library](https://github.com/huggingface/diffusers)

```py
>>> import torch
>>> from diffusers import Krea2Pipeline

>>> pipe = Krea2Pipeline.from_pretrained("{repo_id}", torch_dtype=torch.bfloat16).to("cuda")
>>> image = pipe("{instance_prompt}", num_inference_steps=28, guidance_scale=4.5).images[0]
>>> image.save("output.png")
```
"""
    model_card = load_or_create_model_card(
        repo_id_or_path=repo_id,
        from_training=True,
        license="apache-2.0",
        base_model=card_base_model,
        prompt=instance_prompt,
        model_description=model_description,
        widget=widget_dict,
    )
    tags = [
        "text-to-image",
        "diffusers-training",
        "diffusers",
        "krea2",
        "krea2-diffusers",
    ]

    model_card = populate_model_card(model_card, tags=tags)
    model_card.save(os.path.join(repo_folder, "README.md"))


def log_validation(pipeline, args, accelerator, pipeline_args, epoch, is_final_validation=False):
    args.num_validation_images = args.num_validation_images if args.num_validation_images else 1
    logger.info(
        f"Running validation... \n Generating {args.num_validation_images} images with prompt:"
        f" {args.validation_prompt or args.final_validation_prompt}."
    )
    # Only the VAE needs moving. The transformer (and the text encoder, when it is trained) are the training
    # modules and already on the device; `pipeline.to(dtype=...)` would also cast their fp32-kept norm layers.
    pipeline.vae.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)

    call_kwargs = {}
    if args.validation_num_inference_steps is not None:
        call_kwargs["num_inference_steps"] = args.validation_num_inference_steps
    if args.validation_guidance_scale is not None:
        call_kwargs["guidance_scale"] = args.validation_guidance_scale

    generator = torch.Generator(device=accelerator.device).manual_seed(args.seed) if args.seed is not None else None
    images = []
    for _ in range(args.num_validation_images):
        with torch.autocast(accelerator.device.type, dtype=torch.bfloat16):
            image = pipeline(**pipeline_args, generator=generator, **call_kwargs).images[0]
        images.append(image)

    for tracker in accelerator.trackers:
        phase_name = "test" if is_final_validation else "validation"
        if tracker.name == "tensorboard":
            np_images = np.stack([np.asarray(img) for img in images])
            tracker.writer.add_images(phase_name, np_images, epoch, dataformats="NHWC")
        if tracker.name == "wandb":
            tracker.log(
                {
                    phase_name: [
                        wandb.Image(image, caption=f"{i}: {args.validation_prompt}") for i, image in enumerate(images)
                    ]
                }
            )

    return images


def copy_stochastic_(target: torch.Tensor, source: torch.Tensor):
    """Write fp32 `source` into bf16 `target`, rounding each value up or down at random.

    Round-to-nearest drops any update smaller than half a bf16 step (about 0.4% of the weight), which is most updates
    at fine-tuning learning rates. Stochastic rounding keeps them on average. `source` is overwritten.
    """
    bits = source.view(torch.int32)
    bits.add_(torch.randint_like(bits, 0, 1 << 16))
    bits.bitwise_and_(-65536)
    target.copy_(bits.view(torch.float32))


class FusedAdafactor(torch.optim.Optimizer):
    """Adafactor that updates each parameter during the backward pass, as soon as its gradient is ready.

    Keeping a full set of gradients for the 12B transformer (and the 4B text encoder) would cost as much memory as
    the weights. Instead each parameter steps and drops its gradient in a post-accumulate-grad hook, so only a few
    gradients exist at once. `step()` is a no-op kept for the LR scheduler. This rules out gradient accumulation and
    global gradient-norm clipping; Adafactor's own update clipping (`clip_threshold`) stands in for the latter.

    The update follows `transformers.Adafactor` with `relative_step=False`, `scale_parameter=False` and no first
    moment, except that parameters with more than two dimensions are factored as `(-1, last_dim)`. bf16 parameters
    are updated in fp32 and written back with stochastic rounding. Rows are processed in chunks of about
    `chunk_numel` elements so the fp32 temporaries stay small even for the text encoder's embedding matrix.
    """

    def __init__(
        self, params, lr, weight_decay=0.0, eps=1e-30, clip_threshold=1.0, decay_rate=-0.8, chunk_numel=1 << 24
    ):
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "eps": eps,
            "clip_threshold": clip_threshold,
            "decay_rate": decay_rate,
        }
        super().__init__(params, defaults)
        self.chunk_numel = chunk_numel
        for group_index, group in enumerate(self.param_groups):
            for param in group["params"]:
                if param.requires_grad:
                    param.register_post_accumulate_grad_hook(self._make_hook(group_index))

    def _make_hook(self, group_index):
        # Look the group up by index on every call: `load_state_dict` replaces the group dicts.
        def hook(param):
            self._step_param(param, self.param_groups[group_index])
            param.grad = None

        return hook

    @torch.no_grad()
    def step(self, closure=None):
        # Every parameter already stepped during the backward pass.
        return None

    def load_state_dict(self, state_dict):
        saved_state = state_dict["state"]
        super().load_state_dict(state_dict)
        # torch casts loaded state to each parameter's dtype (bf16 here); put the fp32 statistics back.
        params = [param for group in self.param_groups for param in group["params"]]
        for index, param_state in saved_state.items():
            for key, value in param_state.items():
                if torch.is_tensor(value) and value.is_floating_point():
                    self.state[params[index]][key] = value.to(device=params[index].device, dtype=torch.float32)

    @torch.no_grad()
    def _step_param(self, param, group):
        grad = param.grad
        if grad is None:
            return
        factored = param.dim() >= 2
        num_cols = param.shape[-1] if factored else param.numel()
        grad_2d = grad.reshape(-1, num_cols)
        # `detach()` shares the version counter, so autograd still catches an update to a weight it needs later.
        param_2d = param.detach().view(-1, num_cols)
        num_rows = grad_2d.shape[0]
        rows_per_chunk = max(1, self.chunk_numel // num_cols)
        chunks = [(start, min(start + rows_per_chunk, num_rows)) for start in range(0, num_rows, rows_per_chunk)]

        state = self.state[param]
        if not state:
            state["step"] = 0
            if factored:
                state["exp_avg_sq_row"] = torch.zeros(num_rows, dtype=torch.float32, device=param.device)
                state["exp_avg_sq_col"] = torch.zeros(num_cols, dtype=torch.float32, device=param.device)
            else:
                state["exp_avg_sq"] = torch.zeros(num_cols, dtype=torch.float32, device=param.device)
        state["step"] += 1
        beta2t = 1.0 - state["step"] ** group["decay_rate"]
        eps = group["eps"]

        # Pass 1: update the second-moment estimate (factored into row and column means for matrices).
        if factored:
            row_mean = torch.empty(num_rows, dtype=torch.float32, device=param.device)
            col_sum = torch.zeros(num_cols, dtype=torch.float32, device=param.device)
            for start, end in chunks:
                sq = grad_2d[start:end].to(torch.float32, copy=True).square_().add_(eps)
                row_mean[start:end] = sq.mean(dim=-1)
                col_sum += sq.sum(dim=0)
            state["exp_avg_sq_row"].lerp_(row_mean, 1.0 - beta2t)
            state["exp_avg_sq_col"].lerp_(col_sum / num_rows, 1.0 - beta2t)
            exp_avg_sq_row = state["exp_avg_sq_row"]
            row_factor = (exp_avg_sq_row / exp_avg_sq_row.mean()).rsqrt_().unsqueeze(-1)
            col_factor = state["exp_avg_sq_col"].rsqrt().unsqueeze(0)
        else:
            sq = grad_2d[0].to(torch.float32, copy=True).square_().add_(eps)
            state["exp_avg_sq"].lerp_(sq, 1.0 - beta2t)
            row_factor = None
            col_factor = state["exp_avg_sq"].rsqrt().unsqueeze(0)

        def update_rows(start, end):
            update = grad_2d[start:end].to(torch.float32, copy=True)
            if row_factor is not None:
                update.mul_(row_factor[start:end])
            return update.mul_(col_factor)

        # Pass 2: RMS of the whole update, for Adafactor's update clipping. Kept as a tensor to avoid a host sync.
        sum_sq = torch.zeros((), dtype=torch.float32, device=param.device)
        for start, end in chunks:
            sum_sq += update_rows(start, end).square_().sum()
        rms = (sum_sq / grad.numel()).sqrt_()
        step_size = group["lr"] / (rms / group["clip_threshold"]).clamp_(min=1.0)

        # Pass 3: apply weight decay and the update.
        decay = 1.0 - group["lr"] * group["weight_decay"]
        for start, end in chunks:
            update = update_rows(start, end).mul_(step_size)
            target = param_2d[start:end]
            if target.dtype == torch.float32:
                if decay != 1.0:
                    target.mul_(decay)
                target.sub_(update)
            else:
                weight = target.to(torch.float32)
                if decay != 1.0:
                    weight.mul_(decay)
                weight.sub_(update)
                if target.dtype == torch.bfloat16:
                    copy_stochastic_(target, weight)
                else:
                    target.copy_(weight)


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--train_text_encoder",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Also fine-tune the Qwen3-VL text encoder (--no-train_text_encoder to freeze it). Prompts are then"
            " encoded on every step instead of once up front, and the encoder is saved with the transformer."
        ),
    )
    parser.add_argument(
        "--text_encoder_lr",
        type=float,
        default=None,
        help="Learning rate for the text encoder. Defaults to --learning_rate.",
    )
    parser.add_argument(
        "--validation_num_inference_steps",
        type=int,
        default=None,
        help="num_inference_steps for validation. Defaults to the pipeline's (28 for Krea 2 RAW).",
    )
    parser.add_argument(
        "--validation_guidance_scale",
        type=float,
        default=None,
        help="guidance_scale for validation. Defaults to the pipeline's (4.5 for Krea 2 RAW).",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help=(
            "The name of the Dataset (from the HuggingFace hub) containing the training data of instance images (could be your own, possibly private,"
            " dataset). It can also be a path pointing to a local copy of a dataset in your filesystem,"
            " or to a folder containing files that 🤗 Datasets can understand."
        ),
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--instance_data_dir",
        type=str,
        default=None,
        help=("A folder containing the training data. "),
    )

    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )

    parser.add_argument(
        "--image_column",
        type=str,
        default="image",
        help="The column of the dataset containing the target image. By "
        "default, the standard Image Dataset maps out 'file_name' "
        "to 'image'.",
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default=None,
        help="The column of the dataset containing the instance prompt for each image",
    )

    parser.add_argument("--repeats", type=int, default=1, help="How many times to repeat the training data.")

    parser.add_argument(
        "--class_data_dir",
        type=str,
        default=None,
        required=False,
        help="A folder containing the training data of class images.",
    )
    parser.add_argument(
        "--instance_prompt",
        type=str,
        default=None,
        required=True,
        help="The prompt with identifier specifying the instance, e.g. 'photo of a TOK dog', 'in the style of TOK'",
    )
    parser.add_argument(
        "--class_prompt",
        type=str,
        default=None,
        help="The prompt to specify images in the same class as provided instance images.",
    )
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=512,
        help="Maximum sequence length to use with the Qwen3-VL text encoder.",
    )

    parser.add_argument(
        "--validation_prompt",
        type=str,
        default=None,
        help="A prompt that is used during validation to verify that the model is learning.",
    )

    parser.add_argument(
        "--skip_final_inference",
        default=False,
        action="store_true",
        help="Whether to skip the final inference step upon training completion. This will run intermediate validation inference if `validation_prompt` is provided. Specify to reduce memory.",
    )

    parser.add_argument(
        "--final_validation_prompt",
        type=str,
        default=None,
        help="A prompt that is used during a final validation to verify that the model is learning. Ignored if `--validation_prompt` is provided.",
    )
    parser.add_argument(
        "--num_validation_images",
        type=int,
        default=4,
        help="Number of images that should be generated during validation with `validation_prompt`.",
    )
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=50,
        help=(
            "Run dreambooth validation every X epochs. Dreambooth validation consists of running the prompt"
            " `args.validation_prompt` multiple times: `args.num_validation_images`."
        ),
    )
    parser.add_argument(
        "--with_prior_preservation",
        default=False,
        action="store_true",
        help="Flag to add prior preservation loss.",
    )
    parser.add_argument("--prior_loss_weight", type=float, default=1.0, help="The weight of prior preservation loss.")
    parser.add_argument(
        "--num_class_images",
        type=int,
        default=100,
        help=(
            "Minimal class images for prior preservation loss. If there are not enough images already present in"
            " class_data_dir, additional images will be sampled with class_prompt."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="krea2-dreambooth",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help=(
            "The resolution for input images, all the images in the train/validation dataset will be resized to this"
            " resolution"
        ),
    )
    parser.add_argument(
        "--aspect_ratio_buckets",
        type=str,
        default=None,
        help=(
            "Aspect ratio buckets to use for training. Define as a string of 'h1,w1;h2,w2;...'. "
            "e.g. '1024,1024;768,1360;1360,768;880,1168;1168,880;1248,832;832,1248'. "
            "Requires --use_aspect_ratio_buckets. Images are resized to cover and cropped to the nearest "
            "listed bucket (smaller images are upscaled). When set, --resolution is ignored."
        ),
    )
    parser.add_argument(
        "--use_aspect_ratio_buckets",
        action="store_true",
        help=(
            "Enable aspect-ratio bucketing. Without --aspect_ratio_buckets, the buckets are computed on the "
            "fly from --resolution and capped to each image's own resolution, so smaller images are assigned "
            "to a smaller bucket instead of being upscaled. Provide --aspect_ratio_buckets to use an explicit list."
        ),
    )
    parser.add_argument(
        "--center_crop",
        default=False,
        action="store_true",
        help=(
            "Whether to center crop the input images to the resolution. If not set, the images will be randomly"
            " cropped. The images will be resized to the resolution first before cropping."
        ),
    )
    parser.add_argument(
        "--random_flip",
        action="store_true",
        help="whether to randomly flip images horizontally",
    )
    parser.add_argument(
        "--caption_dropout",
        type=float,
        default=0.0,
        help=(
            "Probability of replacing an instance image's caption with an empty string during training, so that"
            " fraction of samples is trained unconditionally. Improves classifier-free guidance. A common value is"
            " 0.1. Class/prior-preservation captions are never dropped."
        ),
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=4, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--sample_batch_size", type=int, default=4, help="Batch size (per device) for sampling images."
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints can be used both as final"
            " checkpoints in case they are better than the last checkpoint, and are also suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Must be 1: the optimizer steps each weight during the backward pass, so gradients are never kept.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="Learning rate for the transformer (after the potential warmup period).",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of hard resets of the lr in cosine_with_restarts scheduler.",
    )
    parser.add_argument("--lr_power", type=float, default=1.0, help="Power factor of the polynomial scheduler.")
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument(
        "--weighting_scheme",
        type=str,
        default="none",
        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"],
        help=('We default to the "none" weighting scheme for uniform sampling and uniform loss'),
    )
    parser.add_argument(
        "--logit_mean", type=float, default=0.0, help="mean to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--logit_std", type=float, default=1.0, help="std to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--mode_scale",
        type=float,
        default=1.29,
        help="Scale of mode weighting scheme. Only effective when using the `'mode'` as the `weighting_scheme`.",
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.0, help="Decoupled weight decay for the Adafactor optimizer."
    )
    parser.add_argument(
        "--adafactor_clip_threshold",
        type=float,
        default=1.0,
        help="Adafactor update clipping: updates with a larger RMS are scaled down to it.",
    )
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument(
        "--cache_latents",
        action="store_true",
        default=False,
        help="Cache the VAE latents",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--offload",
        action="store_true",
        help="Offload the VAE (and the text encoder when it is frozen) to CPU when they are not used.",
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    if args.dataset_name is None and args.instance_data_dir is None:
        raise ValueError("Specify either `--dataset_name` or `--instance_data_dir`")

    if args.dataset_name is not None and args.instance_data_dir is not None:
        raise ValueError("Specify only one of `--dataset_name` or `--instance_data_dir`")

    if args.gradient_accumulation_steps != 1:
        raise ValueError("--gradient_accumulation_steps must be 1: gradients are applied and freed during backward.")

    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    if args.with_prior_preservation:
        if args.class_data_dir is None:
            raise ValueError("You must specify a data directory for class images.")
        if args.class_prompt is None:
            raise ValueError("You must specify prompt for class images.")
    else:
        # logger is not available yet
        if args.class_data_dir is not None:
            warnings.warn("You need not use --class_data_dir without --with_prior_preservation.")
        if args.class_prompt is not None:
            warnings.warn("You need not use --class_prompt without --with_prior_preservation.")

    return args


class DreamBoothDataset(Dataset):
    """
    A dataset to prepare the instance and class images with the prompts for fine-tuning the model.
    It pre-processes the images.
    """

    def __init__(
        self,
        instance_data_root,
        instance_prompt,
        class_prompt,
        class_data_root=None,
        class_num=None,
        size=1024,
        repeats=1,
        center_crop=False,
        buckets=None,
        use_aspect_ratio_buckets=False,
        bucket_divisibility=16,
        bucket_base_resolutions=None,
    ):
        self.size = size
        self.resolution = size
        self.center_crop = center_crop

        self.instance_prompt = instance_prompt
        self.custom_instance_prompts = None
        self.class_prompt = class_prompt

        # Explicit user-provided bucket list (or None). The concrete list of buckets actually used is
        # built from the data in `self.buckets` during preprocessing below.
        self._explicit_buckets = buckets
        self.use_aspect_ratio_buckets = use_aspect_ratio_buckets
        self.bucket_divisibility = bucket_divisibility
        self.bucket_base_resolutions = bucket_base_resolutions

        # if --dataset_name is provided or a metadata jsonl file is provided in the local --instance_data directory,
        # we load the training data using load_dataset
        if args.dataset_name is not None:
            try:
                from datasets import load_dataset
            except ImportError:
                raise ImportError(
                    "You are trying to load your data using the datasets library. If you wish to train using custom "
                    "captions please install the datasets library: `pip install datasets`. If you wish to load a "
                    "local folder containing images only, specify --instance_data_dir instead."
                )
            # Downloading and loading a dataset from the hub.
            # See more about loading custom images at
            # https://huggingface.co/docs/datasets/v2.0.0/en/dataset_script
            dataset = load_dataset(
                args.dataset_name,
                args.dataset_config_name,
                cache_dir=args.cache_dir,
            )
            # Preprocessing the datasets.
            column_names = dataset["train"].column_names

            # 6. Get the column names for input/target.
            if args.image_column is None:
                image_column = column_names[0]
                logger.info(f"image column defaulting to {image_column}")
            else:
                image_column = args.image_column
                if image_column not in column_names:
                    raise ValueError(
                        f"`--image_column` value '{args.image_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
                    )
            instance_images = dataset["train"][image_column]

            if args.caption_column is None:
                logger.info(
                    "No caption column provided, defaulting to instance_prompt for all images. If your dataset "
                    "contains captions/prompts for the images, make sure to specify the "
                    "column as --caption_column"
                )
                self.custom_instance_prompts = None
            else:
                if args.caption_column not in column_names:
                    raise ValueError(
                        f"`--caption_column` value '{args.caption_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
                    )
                custom_instance_prompts = dataset["train"][args.caption_column]
                # create final list of captions according to --repeats
                self.custom_instance_prompts = []
                for caption in custom_instance_prompts:
                    self.custom_instance_prompts.extend(itertools.repeat(caption, repeats))
        else:
            self.instance_data_root = Path(instance_data_root)
            if not self.instance_data_root.exists():
                raise ValueError("Instance images root doesn't exists.")

            instance_images = [Image.open(path) for path in list(Path(instance_data_root).iterdir())]
            self.custom_instance_prompts = None

        self.instance_images = []
        for img in instance_images:
            self.instance_images.extend(itertools.repeat(img, repeats))

        self.pixel_values = []
        self.buckets = []
        bucket_to_idx = {}
        for image in self.instance_images:
            image = exif_transpose(image)
            if not image.mode == "RGB":
                image = image.convert("RGB")

            width, height = image.size

            # Assign the image to a bucket.
            target = self._bucket_for_image(height, width)
            if target not in bucket_to_idx:
                bucket_to_idx[target] = len(self.buckets)
                self.buckets.append(target)
            bucket_idx = bucket_to_idx[target]

            # based on the bucket assignment, define the transformations
            image = self.train_transform(
                image,
                size=target,
                center_crop=args.center_crop,
                random_flip=args.random_flip,
            )
            self.pixel_values.append((image, bucket_idx))

        self.num_instance_images = len(self.instance_images)
        self._length = self.num_instance_images

        if class_data_root is not None:
            self.class_data_root = Path(class_data_root)
            self.class_data_root.mkdir(parents=True, exist_ok=True)
            self.class_images_path = list(self.class_data_root.iterdir())
            if class_num is not None:
                self.num_class_images = min(len(self.class_images_path), class_num)
            else:
                self.num_class_images = len(self.class_images_path)
            self._length = max(self.num_class_images, self.num_instance_images)
        else:
            self.class_data_root = None

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        example = {}
        instance_image, bucket_idx = self.pixel_values[index % self.num_instance_images]
        example["index"] = index
        example["instance_images"] = instance_image
        example["bucket_idx"] = bucket_idx
        if self.custom_instance_prompts:
            caption = self.custom_instance_prompts[index % self.num_instance_images]
            if caption:
                example["instance_prompt"] = caption
            else:
                example["instance_prompt"] = self.instance_prompt

        else:  # custom prompts were provided, but length does not match size of image dataset
            example["instance_prompt"] = self.instance_prompt

        if self.class_data_root:
            class_image = Image.open(self.class_images_path[index % self.num_class_images])
            class_image = exif_transpose(class_image)

            if not class_image.mode == "RGB":
                class_image = class_image.convert("RGB")
            # Match the class image to the paired instance image's bucket so they can be stacked into one batch.
            example["class_images"] = self.train_transform(
                class_image, size=self.buckets[bucket_idx], center_crop=self.center_crop
            )
            example["class_prompt"] = self.class_prompt

        return example

    def _bucket_for_image(self, height, width):
        # An explicit bucket list takes priority: pick the nearest, upscaling smaller images to cover it.
        if self._explicit_buckets is not None:
            return self._explicit_buckets[find_nearest_bucket(height, width, self._explicit_buckets)]
        # On-the-fly bucketing: cap the ladder to the image's own resolution so smaller images are
        # assigned to a smaller bucket rather than being upscaled (mirrors ostris' bucketing).
        if self.use_aspect_ratio_buckets:
            resolution = min(self.resolution, round((height * width) ** 0.5))
            ladder = generate_aspect_ratio_buckets(
                resolution,
                divisibility=self.bucket_divisibility,
                base_resolutions=self.bucket_base_resolutions,
            )
            return ladder[find_nearest_bucket(height, width, ladder)]
        # No bucketing: a single square bucket reproduces the fixed-size resize + crop.
        return (self.resolution, self.resolution)

    def train_transform(self, image, size, center_crop=False, random_flip=False):
        # Resize preserving aspect ratio so the image covers the bucket, then crop to the bucket size.
        target_height, target_width = size
        width, height = image.size
        scale = max(target_height / height, target_width / width)
        new_height, new_width = round(height * scale), round(width * scale)
        image = TF.resize(image, [new_height, new_width], interpolation=transforms.InterpolationMode.BILINEAR)
        if center_crop:
            image = TF.center_crop(image, size)
        else:
            i, j, h, w = transforms.RandomCrop.get_params(image, output_size=size)
            image = TF.crop(image, i, j, h, w)
        if random_flip and random.random() < 0.5:
            image = TF.hflip(image)
        return TF.normalize(TF.to_tensor(image), [0.5], [0.5])


def collate_fn(examples, with_prior_preservation=False):
    indices = [example["index"] for example in examples]
    pixel_values = [example["instance_images"] for example in examples]
    # Keep instance_prompts unchanged for prompt cache precompute; prompts may be extended with class prompts below.
    instance_prompts = [example["instance_prompt"] for example in examples]
    prompts = [example["instance_prompt"] for example in examples]

    # Concat class and instance examples for prior preservation.
    # We do this to avoid doing two forward passes.
    if with_prior_preservation:
        pixel_values += [example["class_images"] for example in examples]
        prompts += [example["class_prompt"] for example in examples]

    pixel_values = torch.stack(pixel_values)
    # Qwen expects a `num_frames` dimension too.
    if pixel_values.ndim == 4:
        pixel_values = pixel_values.unsqueeze(2)
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()

    batch = {
        "indices": indices,
        "pixel_values": pixel_values,
        "instance_prompts": instance_prompts,
        "prompts": prompts,
    }
    return batch


class BucketBatchSampler(BatchSampler):
    def __init__(self, dataset: DreamBoothDataset, batch_size: int, drop_last: bool = False, seed: int = None):
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size should be a positive integer value, but got batch_size={}".format(batch_size))
        if not isinstance(drop_last, bool):
            raise ValueError("drop_last should be a boolean value, but got drop_last={}".format(drop_last))

        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.generator = random.Random(seed) if seed is not None else random

        # Group indices by bucket
        self.bucket_indices = [[] for _ in range(len(self.dataset.buckets))]
        for idx, (_, bucket_idx) in enumerate(self.dataset.pixel_values):
            self.bucket_indices[bucket_idx].append(idx)

        self.sampler_len = 0
        for indices_in_bucket in self.bucket_indices:
            num_batches, remainder = divmod(len(indices_in_bucket), self.batch_size)
            self.sampler_len += num_batches
            if remainder > 0 and not self.drop_last:
                self.sampler_len += 1

    def __iter__(self):
        batches = []
        for indices_in_bucket in self.bucket_indices:
            shuffled_indices = indices_in_bucket.copy()
            self.generator.shuffle(shuffled_indices)
            for i in range(0, len(shuffled_indices), self.batch_size):
                batch = shuffled_indices[i : i + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                batches.append(batch)

        self.generator.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self):
        return self.sampler_len


class PromptDataset(Dataset):
    "A simple dataset to prepare the prompts to generate class images on multiple GPUs."

    def __init__(self, prompt, num_samples):
        self.prompt = prompt
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        example = {}
        example["prompt"] = self.prompt
        example["index"] = index
        return example


def concat_prompt_embedding_batches(
    *prompt_embedding_pairs: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate prompt embedding batches along the batch dimension for prior preservation.

    Krea 2 tokenizes every prompt to the same fixed sequence length, so the `(B, seq, num_text_layers,
    dim)` embeddings and their `(B, seq)` masks already share a sequence length and can be concatenated
    directly.
    """
    merged_prompt_embeds = torch.cat([prompt_embeds for prompt_embeds, _ in prompt_embedding_pairs], dim=0)
    merged_mask = torch.cat([prompt_embeds_mask for _, prompt_embeds_mask in prompt_embedding_pairs], dim=0)
    return merged_prompt_embeds, merged_mask


def train_main(args):
    if args.report_to == "wandb" and args.hub_token is not None:
        raise ValueError(
            "You cannot use both --report_to=wandb and --hub_token due to a security risk of exposing your token."
            " Please use `hf auth login` to authenticate with the Hub."
        )

    if torch.backends.mps.is_available() and args.mixed_precision == "bf16":
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    logging_dir = Path(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[kwargs],
    )

    # Disable AMP for MPS.
    if torch.backends.mps.is_available():
        accelerator.native_amp = False

    if args.report_to == "wandb":
        if not is_wandb_available():
            raise ImportError("Make sure to install wandb if you want to use it for logging during training.")

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Generate class images if prior preservation is enabled.
    if args.with_prior_preservation:
        class_images_dir = Path(args.class_data_dir)
        if not class_images_dir.exists():
            class_images_dir.mkdir(parents=True)
        cur_class_images = len(list(class_images_dir.iterdir()))

        if cur_class_images < args.num_class_images:
            pipeline = Krea2Pipeline.from_pretrained(
                args.pretrained_model_name_or_path,
                torch_dtype=torch.bfloat16 if args.mixed_precision == "bf16" else torch.float16,
                revision=args.revision,
                variant=args.variant,
            )
            pipeline.set_progress_bar_config(disable=True)

            num_new_images = args.num_class_images - cur_class_images
            logger.info(f"Number of class images to sample: {num_new_images}.")

            sample_dataset = PromptDataset(args.class_prompt, num_new_images)
            sample_dataloader = torch.utils.data.DataLoader(sample_dataset, batch_size=args.sample_batch_size)

            sample_dataloader = accelerator.prepare(sample_dataloader)
            pipeline.to(accelerator.device)

            for example in tqdm(
                sample_dataloader, desc="Generating class images", disable=not accelerator.is_local_main_process
            ):
                images = pipeline(example["prompt"]).images

                for i, image in enumerate(images):
                    hash_image = insecure_hashlib.sha1(image.tobytes()).hexdigest()
                    image_filename = class_images_dir / f"{example['index'][i] + cur_class_images}-{hash_image}.jpg"
                    image.save(image_filename)

            pipeline.to("cpu")
            del pipeline
            free_memory()

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

        if args.push_to_hub:
            repo_id = create_repo(
                repo_id=args.hub_model_id or Path(args.output_dir).name,
                exist_ok=True,
            ).repo_id

    # Load the tokenizers
    tokenizer = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="tokenizer",
        revision=args.revision,
    )

    # Every model is kept in this dtype, including the ones being trained: there are no fp32 master weights. The
    # optimizer updates bf16 weights through stochastic rounding (see `FusedAdafactor`).
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Load scheduler and models
    # Krea 2's scheduler uses resolution-aware dynamic shifting, so the static `shift` is ignored for the training
    # sigma grid; load it straight from the checkpoint config.
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler", revision=args.revision
    )
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)
    vae = AutoencoderKLQwenImage.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        revision=args.revision,
        variant=args.variant,
    )
    latents_mean = (torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1)).to(accelerator.device)
    latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(accelerator.device)
    # transformers 5 swaps in Hub kernels by default, and switches them to training kernels on `.train()`. Those need
    # Triton, which Windows lacks, so keep the plain PyTorch layers for a text encoder that is trained.
    text_encoder_kwargs = {"use_kernels": False} if args.train_text_encoder else {}
    text_encoder = Qwen3VLModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="text_encoder",
        revision=args.revision,
        torch_dtype=weight_dtype,
        **text_encoder_kwargs,
    )
    transformer = Krea2Transformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        revision=args.revision,
        variant=args.variant,
        torch_dtype=weight_dtype,
    )

    vae.requires_grad_(False)
    transformer.requires_grad_(True)
    text_encoder.requires_grad_(args.train_text_encoder)

    if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    # Move without a dtype: `from_pretrained` already loaded `weight_dtype` and kept the norm layers listed in
    # `_keep_in_fp32_modules` in fp32, which `.to(dtype=...)` would undo. On Windows, whatever does not fit in VRAM
    # spills into shared system memory (the driver's sysmem fallback) instead of raising an out-of-memory error.
    vae.to(accelerator.device if not args.offload else "cpu", dtype=weight_dtype)
    transformer.to(accelerator.device)
    if args.train_text_encoder or not args.offload:
        text_encoder.to(accelerator.device)

    # Initialize a text encoding pipeline. `text_encoder_select_layers` (which decoder layers to tap) is restored
    # from the pipeline config by `from_pretrained`.
    text_encoding_pipeline = Krea2Pipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        vae=None,
        transformer=None,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        scheduler=None,
    )

    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
        if args.train_text_encoder:
            text_encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = args.learning_rate * args.train_batch_size * accelerator.num_processes
        if args.text_encoder_lr is not None:
            args.text_encoder_lr = args.text_encoder_lr * args.train_batch_size * accelerator.num_processes

    params_to_optimize = [{"params": list(transformer.parameters()), "lr": args.learning_rate}]
    if args.train_text_encoder:
        # The vision tower and the decoder layers past the last tapped one never receive gradients; their hooks
        # simply never fire, so they stay unchanged.
        params_to_optimize.append(
            {"params": list(text_encoder.parameters()), "lr": args.text_encoder_lr or args.learning_rate}
        )

    optimizer = FusedAdafactor(
        params_to_optimize,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        clip_threshold=args.adafactor_clip_threshold,
    )

    # Resolve the bucketing mode. Bucketing must be enabled explicitly with --use_aspect_ratio_buckets;
    # a bucket list without that flag is an error. With the flag, an explicit --aspect_ratio_buckets list
    # drives assignment, otherwise buckets are computed on the fly inside the dataset. Without the flag a
    # single square bucket reproduces the fixed-size resize + crop.
    if args.aspect_ratio_buckets is not None and not args.use_aspect_ratio_buckets:
        raise ValueError("--aspect_ratio_buckets requires --use_aspect_ratio_buckets to be set.")
    if args.aspect_ratio_buckets is not None:
        buckets = parse_buckets_string(args.aspect_ratio_buckets)
        use_aspect_ratio_buckets = False
        logger.info(f"Using explicit aspect ratio buckets: {buckets}")
    elif args.use_aspect_ratio_buckets:
        buckets = None
        use_aspect_ratio_buckets = True
        logger.info(
            "No --aspect_ratio_buckets provided; auto-computing aspect ratio buckets on the fly from --resolution."
        )
    else:
        buckets = [(args.resolution, args.resolution)]
        use_aspect_ratio_buckets = False

    # Dataset and DataLoaders creation:
    train_dataset = DreamBoothDataset(
        instance_data_root=args.instance_data_dir,
        instance_prompt=args.instance_prompt,
        class_prompt=args.class_prompt,
        class_data_root=args.class_data_dir if args.with_prior_preservation else None,
        class_num=args.num_class_images,
        size=args.resolution,
        repeats=args.repeats,
        center_crop=args.center_crop,
        buckets=buckets,
        use_aspect_ratio_buckets=use_aspect_ratio_buckets,
    )
    # A trained text encoder changes every step, so its prompt embeddings can't be cached.
    cache_prompt_embeds = not args.train_text_encoder
    precompute_latents = args.cache_latents or (cache_prompt_embeds and train_dataset.custom_instance_prompts)
    batch_sampler = BucketBatchSampler(train_dataset, batch_size=args.train_batch_size, drop_last=True, seed=args.seed)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        collate_fn=lambda examples: collate_fn(examples, args.with_prior_preservation),
        num_workers=args.dataloader_num_workers,
    )

    def compute_text_embeddings(prompt, text_encoding_pipeline):
        with torch.no_grad():
            prompt_embeds, prompt_embeds_mask = text_encoding_pipeline.encode_prompt(
                prompt=prompt, max_sequence_length=args.max_sequence_length
            )
        return prompt_embeds, prompt_embeds_mask

    # With a frozen text encoder and no custom instance prompts (i.e. the --instance_prompt is used for all
    # images), we encode the instance prompt once to avoid the redundant encoding.
    if cache_prompt_embeds and not train_dataset.custom_instance_prompts:
        with offload_models(text_encoding_pipeline, device=accelerator.device, offload=args.offload):
            instance_prompt_embeds, instance_prompt_embeds_mask = compute_text_embeddings(
                args.instance_prompt, text_encoding_pipeline
            )

    # Handle class prompt for prior-preservation.
    if cache_prompt_embeds and args.with_prior_preservation:
        with offload_models(text_encoding_pipeline, device=accelerator.device, offload=args.offload):
            class_prompt_embeds, class_prompt_embeds_mask = compute_text_embeddings(
                args.class_prompt, text_encoding_pipeline
            )

    # When caption dropout is enabled, we precompute the empty ("") prompt embedding once and swap it in
    # for randomly selected instance samples at training time (see the training loop below).
    if cache_prompt_embeds and args.caption_dropout > 0:
        with offload_models(text_encoding_pipeline, device=accelerator.device, offload=args.offload):
            empty_prompt_embeds, empty_prompt_embeds_mask = compute_text_embeddings("", text_encoding_pipeline)

    # Validation inputs. A trained text encoder encodes the prompt itself at validation time; a frozen one is
    # freed below, so precompute the prompt and the (empty) negative-prompt embeddings now. Krea 2 RAW samples
    # with classifier-free guidance, which needs the negative prompt.
    validation_prompt = args.validation_prompt or args.final_validation_prompt
    validation_inputs = {}
    if validation_prompt is not None:
        if args.train_text_encoder:
            validation_inputs = {"prompt": validation_prompt, "max_sequence_length": args.max_sequence_length}
        else:
            with offload_models(text_encoding_pipeline, device=accelerator.device, offload=args.offload):
                (validation_inputs["prompt_embeds"], validation_inputs["prompt_embeds_mask"]) = (
                    compute_text_embeddings(validation_prompt, text_encoding_pipeline)
                )
                (
                    validation_inputs["negative_prompt_embeds"],
                    validation_inputs["negative_prompt_embeds_mask"],
                ) = compute_text_embeddings("", text_encoding_pipeline)

    # if cache_latents is set to True, we encode images to latents and store them.
    # Similar to pre-encoding in the case of a single instance prompt, if custom prompts are provided
    # we encode them in advance as well. Caches are keyed by dataset index so they stay correct under
    # aspect-ratio bucketing, where the batch composition differs between the caching pass and training.
    if args.cache_latents:
        instance_latents_cache = [None] * train_dataset.num_instance_images
        class_latents_cache = [None] * train_dataset.num_instance_images if args.with_prior_preservation else None
    if cache_prompt_embeds and train_dataset.custom_instance_prompts:
        prompt_embeds_cache = [None] * train_dataset.num_instance_images
        prompt_embeds_mask_cache = [None] * train_dataset.num_instance_images
    if precompute_latents:
        cache_batch_sampler = BucketBatchSampler(
            train_dataset, batch_size=args.train_batch_size, drop_last=False, seed=args.seed
        )
        cache_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_sampler=cache_batch_sampler,
            collate_fn=lambda examples: collate_fn(examples, args.with_prior_preservation),
            num_workers=args.dataloader_num_workers,
        )
        for batch in tqdm(cache_dataloader, desc="Caching latents"):
            with torch.no_grad():
                sample_indices = batch["indices"]
                if args.cache_latents:
                    with offload_models(vae, device=accelerator.device, offload=args.offload):
                        batch["pixel_values"] = batch["pixel_values"].to(
                            accelerator.device, non_blocking=True, dtype=vae.dtype
                        )
                        latents = vae.encode(batch["pixel_values"]).latent_dist.sample()
                    if args.with_prior_preservation:
                        instance_latents, class_latents = torch.chunk(latents, 2, dim=0)
                    else:
                        instance_latents = latents
                    for i, idx in enumerate(sample_indices):
                        instance_latents_cache[idx] = instance_latents[i : i + 1]
                        if args.with_prior_preservation:
                            class_latents_cache[idx] = class_latents[i : i + 1]
                if cache_prompt_embeds and train_dataset.custom_instance_prompts:
                    with offload_models(text_encoding_pipeline, device=accelerator.device, offload=args.offload):
                        prompt_embeds, prompt_embeds_mask = compute_text_embeddings(
                            batch["instance_prompts"], text_encoding_pipeline
                        )
                    for i, idx in enumerate(sample_indices):
                        prompt_embeds_cache[idx] = prompt_embeds[i : i + 1]
                        prompt_embeds_mask_cache[idx] = prompt_embeds_mask[i : i + 1]

        if args.cache_latents:
            assert all(latents is not None for latents in instance_latents_cache), "Latent cache has unfilled entries."
            if args.with_prior_preservation:
                assert all(latents is not None for latents in class_latents_cache), (
                    "Class latent cache has unfilled entries."
                )
        if cache_prompt_embeds and train_dataset.custom_instance_prompts:
            assert all(embeds is not None for embeds in prompt_embeds_cache), (
                "Prompt embedding cache has unfilled entries."
            )

    # move back to cpu before deleting to ensure memory is freed see: https://github.com/huggingface/diffusers/issues/11376#issue-3008144624
    if args.cache_latents:
        vae = vae.to("cpu")
        del vae

    if not args.train_text_encoder:
        # move back to cpu before deleting to ensure memory is freed see: https://github.com/huggingface/diffusers/issues/11376#issue-3008144624
        text_encoding_pipeline = text_encoding_pipeline.to("cpu")
        del text_encoder, tokenizer, text_encoding_pipeline
    free_memory()

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    # Prepare everything with our `accelerator`. The optimizer and LR scheduler are not prepared: the optimizer
    # steps inside backward hooks, so there is nothing for accelerate to drive. Registering them still puts their
    # state in checkpoints.
    if args.train_text_encoder:
        transformer, text_encoder, train_dataloader = accelerator.prepare(transformer, text_encoder, train_dataloader)
    else:
        transformer, train_dataloader = accelerator.prepare(transformer, train_dataloader)
    accelerator.register_for_checkpointing(optimizer, lr_scheduler)

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_name = "dreambooth-krea2"
        accelerator.init_trackers(tracker_name, config=vars(args))

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the mos recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            global_step = int(path.split("-")[1])

            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch

    else:
        initial_global_step = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
        sigmas = noise_scheduler_copy.sigmas.to(device=accelerator.device, dtype=dtype)
        schedule_timesteps = noise_scheduler_copy.timesteps.to(accelerator.device)
        timesteps = timesteps.to(accelerator.device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def build_inference_pipeline():
        # Reuses the modules being trained, so validation costs no extra weight memory. A frozen text encoder was
        # freed after caching, so validation then runs on the precomputed prompt embeddings.
        components = {"transformer": unwrap_model(transformer), "text_encoder": None, "tokenizer": None}
        if args.train_text_encoder:
            components.update(text_encoder=unwrap_model(text_encoder), tokenizer=tokenizer)
        return Krea2Pipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            revision=args.revision,
            variant=args.variant,
            torch_dtype=weight_dtype,
            **components,
        )

    # Keep the most recent validation batch around so the model card gallery is populated even when
    # `--skip_final_inference` is set (we fall back to the last interim images).
    images = []

    for epoch in range(first_epoch, args.num_train_epochs):
        transformer.train()
        if args.train_text_encoder:
            text_encoder.train()

        for batch in train_dataloader:
            sample_indices = batch["indices"]
            n_inst = len(sample_indices)

            if args.train_text_encoder:
                # Encode this batch's prompts with gradients. Caption dropout swaps an instance caption for the
                # empty prompt so the sample trains unconditionally; class/prior captions are never dropped.
                prompts = [
                    "" if args.caption_dropout > 0 and random.random() < args.caption_dropout else prompt
                    for prompt in batch["instance_prompts"]
                ]
                if args.with_prior_preservation:
                    prompts = prompts + [args.class_prompt] * n_inst
                prompt_embeds, prompt_embeds_mask = text_encoding_pipeline.encode_prompt(
                    prompt=prompts, max_sequence_length=args.max_sequence_length, device=accelerator.device
                )
                prompt_embeds = prompt_embeds.to(dtype=weight_dtype)
            else:
                # Assemble this batch's instance prompt embeddings as one (embeds, mask) pair per sample,
                # gathered by dataset index so they stay aligned with the latents under aspect-ratio bucketing.
                if train_dataset.custom_instance_prompts:
                    instance_pairs = [
                        (prompt_embeds_cache[idx], prompt_embeds_mask_cache[idx]) for idx in sample_indices
                    ]
                else:
                    instance_pairs = [(instance_prompt_embeds, instance_prompt_embeds_mask)] * n_inst

                # Caption dropout: replace a sample's caption embedding with the empty-prompt embedding so it
                # trains unconditionally. Only instance captions are dropped, never class/prior captions.
                if args.caption_dropout > 0:
                    instance_pairs = [
                        (empty_prompt_embeds, empty_prompt_embeds_mask)
                        if random.random() < args.caption_dropout
                        else pair
                        for pair in instance_pairs
                    ]

                # collate_fn orders batches as [instance..., class...]; keep the prompt embeddings in the same order.
                prompt_pairs = instance_pairs
                if args.with_prior_preservation:
                    prompt_pairs = prompt_pairs + [(class_prompt_embeds, class_prompt_embeds_mask)] * n_inst
                prompt_embeds, prompt_embeds_mask = concat_prompt_embedding_batches(*prompt_pairs)

            # Convert images to latent space
            if args.cache_latents:
                model_input = torch.cat([instance_latents_cache[idx] for idx in sample_indices], dim=0)
                if args.with_prior_preservation:
                    model_input = torch.cat(
                        [model_input, torch.cat([class_latents_cache[idx] for idx in sample_indices], dim=0)],
                        dim=0,
                    )
            else:
                with offload_models(vae, device=accelerator.device, offload=args.offload):
                    pixel_values = batch["pixel_values"].to(dtype=vae.dtype)
                    model_input = vae.encode(pixel_values).latent_dist.sample()

            model_input = (model_input - latents_mean) * latents_std
            model_input = model_input.to(dtype=weight_dtype)

            # Sample noise that we'll add to the latents
            noise = torch.randn_like(model_input)
            bsz = model_input.shape[0]

            # Sample a random timestep for each image
            # for weighting schemes where we sample timesteps non-uniformly
            u = compute_density_for_timestep_sampling(
                weighting_scheme=args.weighting_scheme,
                batch_size=bsz,
                logit_mean=args.logit_mean,
                logit_std=args.logit_std,
                mode_scale=args.mode_scale,
            )
            indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
            timesteps = noise_scheduler_copy.timesteps[indices].to(device=model_input.device)

            # Add noise according to flow matching.
            # zt = (1 - texp) * x + texp * z1
            sigmas = get_sigmas(timesteps, n_dim=model_input.ndim, dtype=model_input.dtype)
            noisy_model_input = (1.0 - sigmas) * model_input + sigmas * noise

            # Predict the noise residual.
            # Pack the latents into 2x2 patches: (B, C, 1, H, W) -> (B, (H/2)*(W/2), C*4).
            # Inlined from `Krea2Pipeline._pack_latents` (patch_size=2): that pipeline method is an
            # instance method (uses `self.patch_size`), so it can't be invoked at the class level here.
            noisy_model_input = noisy_model_input.permute(0, 2, 1, 3, 4)
            bsz_pack, c_pack = model_input.shape[0], model_input.shape[1]
            h_pack, w_pack, p_pack = model_input.shape[3], model_input.shape[4], 2
            packed_noisy_model_input = noisy_model_input.view(
                bsz_pack, c_pack, h_pack // p_pack, p_pack, w_pack // p_pack, p_pack
            )
            packed_noisy_model_input = packed_noisy_model_input.permute(0, 2, 4, 1, 3, 5)
            packed_noisy_model_input = packed_noisy_model_input.reshape(
                bsz_pack, (h_pack // p_pack) * (w_pack // p_pack), c_pack * p_pack * p_pack
            )
            # Rotary coordinates for the combined [text, image] sequence. A batch is single-bucket, so all
            # images share a resolution; derive the latent grid from the latents to support aspect-ratio
            # buckets and reuse a single set of position ids for the whole batch.
            latent_height, latent_width = model_input.shape[3], model_input.shape[4]
            grid_height = latent_height // 2
            grid_width = latent_width // 2
            position_ids = Krea2Pipeline.prepare_position_ids(
                prompt_embeds.shape[1], grid_height, grid_width, accelerator.device
            )
            model_pred = transformer(
                hidden_states=packed_noisy_model_input,
                encoder_hidden_states=prompt_embeds,
                timestep=timesteps / 1000,
                position_ids=position_ids,
                encoder_attention_mask=prompt_embeds_mask,
                return_dict=False,
            )[0]
            # Unpack the predicted patches back to a latent grid. Inlined from
            # `Krea2Pipeline._unpack_latents` (patch_size=2): that pipeline method is an instance method
            # (uses `self.patch_size`/`self.vae_scale_factor`), so it can't be invoked at the class level here.
            p_un = 2
            bsz_un, _, ch_un = model_pred.shape
            h_un = latent_height
            w_un = latent_width
            model_pred = model_pred.view(bsz_un, h_un // p_un, w_un // p_un, ch_un // (p_un * p_un), p_un, p_un)
            model_pred = model_pred.permute(0, 3, 1, 4, 2, 5)
            model_pred = model_pred.reshape(bsz_un, ch_un // (p_un * p_un), 1, h_un, w_un)

            # these weighting schemes use a uniform timestep sampling
            # and instead post-weight the loss
            weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)

            target = noise - model_input
            if args.with_prior_preservation:
                # Chunk the noise and model_pred into two parts and compute the loss on each part separately.
                model_pred, model_pred_prior = torch.chunk(model_pred, 2, dim=0)
                target, target_prior = torch.chunk(target, 2, dim=0)
                weighting, weighting_prior = torch.chunk(weighting, 2, dim=0)

                # Compute prior loss
                prior_loss = torch.mean(
                    (weighting_prior.float() * (model_pred_prior.float() - target_prior.float()) ** 2).reshape(
                        target_prior.shape[0], -1
                    ),
                    1,
                )
                prior_loss = prior_loss.mean()

            # Compute regular loss.
            loss = torch.mean(
                (weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1),
                1,
            )
            loss = loss.mean()

            if args.with_prior_preservation:
                # Add the prior loss to the instance loss.
                loss = loss + args.prior_loss_weight * prior_loss

            # The optimizer steps every weight inside this call, as each gradient is ready (see `FusedAdafactor`).
            accelerator.backward(loss)
            optimizer.step()
            lr_scheduler.step()

            progress_bar.update(1)
            global_step += 1

            if accelerator.is_main_process or accelerator.distributed_type == DistributedType.DEEPSPEED:
                if global_step % args.checkpointing_steps == 0:
                    # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                    if args.checkpoints_total_limit is not None:
                        checkpoints = os.listdir(args.output_dir)
                        checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                        checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                        # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                        if len(checkpoints) >= args.checkpoints_total_limit:
                            num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                            removing_checkpoints = checkpoints[0:num_to_remove]

                            logger.info(
                                f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                            )
                            logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

                            for removing_checkpoint in removing_checkpoints:
                                removing_checkpoint = os.path.join(args.output_dir, removing_checkpoint)
                                shutil.rmtree(removing_checkpoint)

                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path)
                    logger.info(f"Saved state to {save_path}")

            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

        if accelerator.is_main_process:
            if args.validation_prompt is not None and epoch % args.validation_epochs == 0:
                pipeline = build_inference_pipeline()
                transformer.eval()
                if args.train_text_encoder:
                    text_encoder.eval()
                images = log_validation(
                    pipeline=pipeline, args=args, accelerator=accelerator, pipeline_args=validation_inputs, epoch=epoch
                )
                transformer.train()
                if args.train_text_encoder:
                    text_encoder.train()
                del pipeline
                free_memory()

    # Save the full pipeline: the trained transformer (and text encoder), plus the base model's other components.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        transformer = unwrap_model(transformer)
        transformer.eval()
        pipeline_components = {"transformer": transformer}
        if args.train_text_encoder:
            text_encoder = unwrap_model(text_encoder)
            text_encoder.eval()
            pipeline_components.update(text_encoder=text_encoder, tokenizer=tokenizer)
        pipeline = Krea2Pipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            revision=args.revision,
            variant=args.variant,
            torch_dtype=weight_dtype,
            **pipeline_components,
        )
        pipeline.save_pretrained(args.output_dir)
        logger.info(f"Saved the fine-tuned pipeline to {args.output_dir}")
        del pipeline
        free_memory()

        # `images` keeps the last interim validation batch (if any) as the gallery fallback; final
        # inference below overwrites it with freshly generated images when it runs.
        should_run_final_inference = not args.skip_final_inference and validation_prompt is not None
        if should_run_final_inference:
            pipeline = build_inference_pipeline()
            images = log_validation(
                pipeline=pipeline,
                args=args,
                accelerator=accelerator,
                pipeline_args=validation_inputs,
                epoch=epoch,
                is_final_validation=True,
            )
            del pipeline
            free_memory()

        save_model_card(
            (args.hub_model_id or Path(args.output_dir).name) if not args.push_to_hub else repo_id,
            images=images,
            base_model=args.pretrained_model_name_or_path,
            instance_prompt=args.instance_prompt,
            validation_prompt=validation_prompt,
            repo_folder=args.output_dir,
            train_text_encoder=args.train_text_encoder,
        )

        if args.push_to_hub:
            upload_folder(
                repo_id=repo_id,
                folder_path=args.output_dir,
                commit_message="End of training",
                ignore_patterns=["step_*", "epoch_*", "checkpoint-*"],
            )

        images = None

    accelerator.end_training()


def main():
    """
    Fully fine-tune Krea 2 RAW (every transformer weight, and optionally the text encoder) with the settings below.

    One-time setup (Anaconda Prompt or any shell where `conda` works), from the repo root:

        conda create -n diffusers python=3.12 -y --override-channels -c conda-forge
        conda activate diffusers
        pip install uv
        uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
        uv pip install -e . -r examples/dreambooth/requirements_krea2.txt
        hf auth login

    Also accept the license on the Hugging Face page of krea/Krea-2-Raw.

    Each run, in cmd.exe from the repo root:

        conda activate diffusers
        examples\\dreambooth\\my_run_krea2_full.bat

    Extra flags go after the .bat and override the settings below, e.g. `--max_train_steps=20` for a quick speed
    test, or `--no-train_text_encoder` to freeze the text encoder.

    Memory: the bf16 weights alone (about 24 GB transformer + 9 GB text encoder) plus activations exceed 32 GB of
    VRAM. On Windows the overflow spills into shared system memory instead of failing, which is slower; Task
    Manager > Performance > GPU shows it as "Shared GPU memory". The progress bar's s/it is the speed to compare.
    Gradients are never stored as a set (`FusedAdafactor` steps each weight during backward), and Adafactor's
    factored statistics are tiny, so the weights are nearly the whole footprint.

    Watching a run: in a second cmd.exe from the repo root,

        conda activate diffusers
        tensorboard --logdir examples\\dreambooth\\trained-krea2-full\\logs

    then open http://localhost:6006. Scalars shows `loss` and `lr` per step; Images shows samples from the model
    being trained (`validation` every `validation_epochs` epochs, `test` for the final ones).

    Output files, all in `output_dir` (examples\\dreambooth\\trained-krea2-full by default):

        model_index.json, transformer\\,   the fine-tuned pipeline, loadable with
        text_encoder\\, tokenizer\\,        Krea2Pipeline.from_pretrained("examples/dreambooth/trained-krea2-full").
        vae\\, scheduler\\                  It is a RAW model: sample with ~28 steps and guidance_scale=4.5.
        image_0.png, ...                  final sample images
        README.md                         model card describing the run
        checkpoint-<step>\\                saved every `checkpointing_steps` (last 2 kept), about 33 GB each:
                                          model weights plus optimizer, LR scheduler and RNG state. Resume with
                                          `my_run_krea2_full.bat --resume_from_checkpoint=latest`
        logs\\                             TensorBoard event files (see above)
    """
    # Launch settings for an RTX 5090 (32 GB) with 96 GB of system RAM. Edit them here. Any flag passed on the
    # command line is applied after these, so it wins.
    script_dir = Path(__file__).resolve().parent

    instance_dir = script_dir / "dog"
    instance_prompt = "a photo of sks dog"
    validation_prompt = instance_prompt
    output_dir = script_dir / "trained-krea2-full"

    # Fine-tune RAW, the non-distilled base. Turbo is distilled and should not be trained directly.
    model = "krea/Krea-2-Raw"

    # True: also fine-tune the Qwen3-VL text encoder (prompts are encoded every step). False: freeze it, encode
    # the prompts once up front and free it, which saves about 9 GB.
    train_text_encoder = True

    resolution = 1024
    learning_rate = 1e-5  # transformer
    text_encoder_lr = 5e-6
    lr_warmup_steps = 50
    max_train_steps = 1000
    checkpointing_steps = 500
    validation_epochs = 50

    defaults = [
        f"--pretrained_model_name_or_path={model}",
        f"--instance_data_dir={instance_dir}",
        f"--instance_prompt={instance_prompt}",
        f"--validation_prompt={validation_prompt}",
        "--num_validation_images=1",  # each image is 28 steps with guidance on the full model
        f"--output_dir={output_dir}",
        "--mixed_precision=bf16",
        "--allow_tf32",
        f"--resolution={resolution}",
        "--train_batch_size=1",
        "--gradient_checkpointing",
        "--cache_latents",  # encode images once, then free the VAE
        "--offload",  # keep the VAE (and a frozen text encoder) in CPU RAM until needed
        f"--learning_rate={learning_rate}",
        "--lr_scheduler=constant_with_warmup",
        f"--lr_warmup_steps={lr_warmup_steps}",
        f"--max_train_steps={max_train_steps}",
        f"--checkpointing_steps={checkpointing_steps}",
        "--checkpoints_total_limit=2",
        f"--validation_epochs={validation_epochs}",
        "--dataloader_num_workers=0",  # worker processes are slow to spawn on Windows, and latents are cached
        "--report_to=tensorboard",
        "--seed=0",
    ]
    if train_text_encoder:
        defaults += ["--train_text_encoder", f"--text_encoder_lr={text_encoder_lr}"]

    # DreamBoothDataset reads the module-level `args` (as upstream, where `__main__` defines it).
    global args
    args = parse_args(defaults + sys.argv[1:])
    train_main(args)


if __name__ == "__main__":
    main()
