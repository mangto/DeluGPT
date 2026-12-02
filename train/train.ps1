# Data prep (skips finished parts) + base pretraining (resumes from ckpt/base/latest.pt).
# Stop any time with Ctrl+C (a checkpoint is saved first); run again to continue.
# Output is also appended to logs/pretrain.log by pretrain.py itself (no pipe, so Ctrl+C can save).
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)  # project root
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path "tokenizer\tokenizer.json")) { & $py prepare\prepare_data.py tokenizer }
& $py prepare\prepare_data.py tokenize
& $py -u train\pretrain.py @args
