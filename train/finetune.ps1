# After base pretraining: context extension 2048 -> 4096, then chat fine-tuning (SFT).
#   powershell -ExecutionPolicy Bypass -File .\train\finetune.ps1
# Waits while pretrain.py (the base run) is still going, so it can be started early. Every stage resumes
# from its own checkpoint, so after a stop (Ctrl+C or a crash) just run it again.
#   1. long context : ckpt/base/model.pt -> ckpt/long/  (0.3B tokens at 4096, ~5.5h, log: logs/long.log)
#   2. SFT          : ckpt/long/model.pt -> ckpt/sft/   (1 epoch of data/sft, ~5.6h, log: ckpt/sft/sft.log)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)  # project root
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"

function Test-BaseRunning {
    $p = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
         Where-Object { $_.CommandLine -like '*pretrain.py*' -and $_.CommandLine -notlike '*ckpt/long*' }
    return [bool]$p
}

# ---------------------------------------------------------------- 0. wait for the base model
while (Test-BaseRunning) {
    Write-Host ("[{0}] base pretraining still running, checking again in 2 min" -f (Get-Date -Format "HH:mm"))
    Start-Sleep -Seconds 120
}
& $py -c "import torch,sys; s=torch.load('ckpt/base/model.pt',map_location='cpu',weights_only=False)['step']; print('base model step',s); sys.exit(0 if s>=40055 else 1)"
if ($LASTEXITCODE -ne 0) { throw "base pretraining has not reached step 40055; run .\train\train.ps1 first" }
if (-not (Test-Path "ckpt/base/snapshots/model_step40055.pt")) {
    Copy-Item "ckpt/base/model.pt" "ckpt/base/snapshots/model_step40055.pt"
    Write-Host "saved ckpt/base/snapshots/model_step40055.pt"
}

# ---------------------------------------------------------------- 1. context extension
New-Item -ItemType Directory -Force ckpt/long | Out-Null
if (-not (Test-Path "ckpt/long/eval_base.json")) {
    & $py train\eval_long.py ckpt/base/model.pt --out ckpt/long/eval_base.json
}
& $py -u train\pretrain.py --init ckpt/base/model.pt --out ckpt/long --seq_len 4096 --micro_bs 1 `
    --target_tokens 0.3e9 --mix train/data_mix_long.json --warmup_steps 50 --warmdown_frac 1.0 --final_lr_frac 0 `
    --muon_lr 0.002 --embed_lr 0.02 --head_lr 0.0004 --scalar_lr 0.001 `
    --log_file logs/long.log --snapshot_every 0 --sample_every 500
if ($LASTEXITCODE -ne 0) { throw "context extension failed (see logs/long.log)" }
# Ctrl+C makes pretrain.py save and exit normally: only go on when the stage is complete (1145 steps)
& $py -c "import torch,sys; s=torch.load('ckpt/long/latest.pt',map_location='cpu',weights_only=False)['step']; print('long-context step',s); sys.exit(0 if s>=1145 else 1)"
if ($LASTEXITCODE -ne 0) { throw "context extension stopped early; run .\train\finetune.ps1 again to continue" }
& $py train\eval_long.py ckpt/long/model.pt --out ckpt/long/eval_long.json

# ---------------------------------------------------------------- 2. SFT
& $py -u train\sft.py --init ckpt/long/model.pt
if ($LASTEXITCODE -ne 0) { throw "SFT failed (see ckpt/sft/sft.log)" }
Write-Host "done: chat with  .\.venv\Scripts\python.exe app\chat.py"
