@echo off
rem Krea 2 LoRA training. Settings live in main() of my_train_dreambooth_lora_krea2.py.
rem Extra flags are passed through and override them, e.g. my_run_krea2_lora.bat --max_train_steps=2000
accelerate launch --num_processes=1 --num_machines=1 --mixed_precision=bf16 --dynamo_backend=no "%~dp0my_train_dreambooth_lora_krea2.py" %*
