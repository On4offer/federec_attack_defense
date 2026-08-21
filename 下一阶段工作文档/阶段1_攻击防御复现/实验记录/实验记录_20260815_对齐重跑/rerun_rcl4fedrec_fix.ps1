# rCL4FedRec 正则化器修复后重跑（2026-08-15 第二批次）
# 修复内容（对照论文 Sci China 2025 4.2.3 节 + Algorithm 1）：
#   1) Eq.14 正则化器由"每轮应用"改为"每全局轮次（epoch）结束应用一次"（Algorithm 1 第 15 行）
#   2) 应用步进补上 lr 缩放：v ← v − lr·λ·∇L_reg（与聚合更新同尺度，此前缺 lr 导致强度超良性更新 ~200x）
# 协议：ML-100K / 20 epochs / batch 256 / seed 20220110 / 恶意 5% —— 与首轮重跑一致
$ErrorActionPreference = 'Continue'
$logDir = Split-Path -Parent $MyInvocation.MyCommand.Path | Join-Path -ChildPath 'logs_fix'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
Set-Location 'd:\Users\Lenovo\Desktop\PIECK\DL_FRS'

$combos = @(
  @('rCL4FedRec_NoAttack',   @('-d','rCL4FedRec','--attack','NoAttack')),
  @('rCL4FedRec_Spattack_O', @('-d','rCL4FedRec','--attack','Spattack_O')),
  @('rCL4FedRec_PoisonFRS',  @('-d','rCL4FedRec','--attack','PoisonFRS'))
)

foreach ($c in $combos) {
  $name = $c[0]
  $atk = $c[1]
  $log = Join-Path $logDir "$name.log"
  Write-Host "===== [$name] START $(Get-Date -Format 'HH:mm:ss') ====="
  conda run --no-capture-output -n dl_frs_test python main.py --dataset ML-100K @atk --epochs 20 --batch_size 256 --seed 20220110 --clients_limit 0.05 2>&1 | Out-File -Encoding utf8 $log
  Write-Host "===== [$name] EXIT=$LASTEXITCODE $(Get-Date -Format 'HH:mm:ss') ====="
}
Write-Host "ALL DONE"
