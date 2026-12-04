@echo off
rem Krea 2 full fine-tune. Settings live in main() of my_train_dreambooth_krea2.py.
rem Extra flags are passed through and override them, e.g. my_run_krea2_full.bat --max_train_steps=20
accelerate launch --num_processes=1 --num_machines=1 --mixed_precision=bf16 --dynamo_backend=no "%~dp0my_train_dreambooth_krea2.py" %*
