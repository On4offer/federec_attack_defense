# 对齐后重跑：受影响组合 20-epoch 实验（2026-08-15）
# 协议：ML-100K / 20 epochs / batch 256 / seed 20220110 / 恶意 5%
# 覆盖：Spattack-O/L×S/D、Spattack-Subgroup（攻击对齐版）+ HiCS/UNION/rCL4FedRec（防御对齐版）
# 命名与官方 README 一致：官方 "-D" = 不采样（全物品）、"-S" = --sample_items（按流行度采样）。
# 注：2026-08-15 首轮重跑时曾把 D/S 名写反（当时的 *_S 实为官方 -D、*_D 实为官方 -S），
#     语义与代码行为均正确，仅标签对调；本脚本已按官方修正，logs 旧文件若需复用请参照此注。
$ErrorActionPreference = 'Continue'
$logDir = Split-Path -Parent $MyInvocation.MyCommand.Path | Join-Path -ChildPath 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
Set-Location 'd:\Users\Lenovo\Desktop\PIECK\DL_FRS'

$combos = @(
  @('NoDefense_Spattack_O_D',        @('-d','NoDefense','--attack','Spattack_O')),
  @('NoDefense_Spattack_O_S',        @('-d','NoDefense','--attack','Spattack_O','--spattack_sample_items')),
  @('NoDefense_Spattack_L_D',        @('-d','NoDefense','--attack','Spattack_L')),
  @('NoDefense_Spattack_L_S',        @('-d','NoDefense','--attack','Spattack_L','--spattack_sample_items')),
  @('NoDefense_SpattackSubgroup',    @('-d','NoDefense','--attack','SpattackSubgroup')),
  @('HiCS_NoAttack',                 @('-d','HiCS','--attack','NoAttack')),
  @('UNION_NoAttack',                @('-d','UNION','--attack','NoAttack')),
  @('rCL4FedRec_NoAttack',           @('-d','rCL4FedRec','--attack','NoAttack')),
  @('HiCS_Spattack_O',               @('-d','HiCS','--attack','Spattack_O')),
  @('UNION_Spattack_O',              @('-d','UNION','--attack','Spattack_O')),
  @('rCL4FedRec_Spattack_O',         @('-d','rCL4FedRec','--attack','Spattack_O')),
  @('rCL4FedRec_PoisonFRS',          @('-d','rCL4FedRec','--attack','PoisonFRS'))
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
