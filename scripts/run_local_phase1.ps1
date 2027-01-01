[CmdletBinding()]
param([Parameter(Mandatory)][string]$Smoke)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$Lab = (Resolve-Path '..\..').Path
$Python = Join-Path $Lab '.venv\Scripts\python.exe'
$Train = Join-Path $Lab 'artifacts\train'
$Smoke = (Resolve-Path -LiteralPath $Smoke).Path
$env:OMP_NUM_THREADS = '6'
$env:OPENBLAS_NUM_THREADS = '6'
$env:PYTHONUNBUFFERED = '1'
if ((git branch --show-current) -ne 'feat/p1-local-experiments') { throw 'Wrong branch' }

function Invoke-LabModule {
    & $Python -m @args
    if ($LASTEXITCODE -ne 0) { throw "Lab command failed $args" }
}

function Save-CampaignReport([string]$Milestone) {
    Invoke-LabModule train.local_campaign --smoke $Smoke
    git add -- SESSION7_REPORT.md
    if ($LASTEXITCODE -ne 0) { throw 'Staging failed' }
    git diff --cached --quiet -- SESSION7_REPORT.md
    if ($LASTEXITCODE -eq 1) {
        git commit -S -m "report(session7): $Milestone" -- SESSION7_REPORT.md
        if ($LASTEXITCODE -ne 0) { throw 'SSH signing failed' }
    }
}

# The Python entrypoints own the lock. Never hold it while waiting for another process.
Save-CampaignReport 'G0 smoke gate'
$Arms = @('p30m_arm0_baseline','p30m_arm1_m0','p30m_arm2_m1_v3','p30m_arm3_m2',
          'p30m_arm4_m3','p30m_arm5_m4','p50m_win_ep2')
for ($i = 0; $i -lt $Arms.Count; $i++) {
    $Out = Join-Path $Train $Arms[$i]
    $Micro = @(8,8,8,4,4,4,4)[$i]
    $Cuts = @('ck_100')
    if ($i -eq 6) { $Cuts = @('ck_050','ck_075','pre_soup','ck_100') }
    if (-not (Test-Path -LiteralPath "$Out\resumen.json")) {
        if ($i -eq 0) {
            Invoke-LabModule train.run_baseline_proxy --out $Out --seed 101 --microbatch 8 --vram-fraction 0.84
        } else {
            $Rung = "p30m_m$($i-1)"
            $Extra = @()
            $Decision = Get-Content -Raw -LiteralPath "$Train\session7.json" | ConvertFrom-Json
            if ($i -eq 5) { $Extra += @('--parent', $Decision.parent) }
            if ($i -eq 6) {
                $Rung = 'p50m_win_ep2'
                if (-not $Decision.winner) { throw 'No passing Quijote trunk for G7' }
                if ($Decision.winner -eq 'm4') {
                    $Extra += @('--growth','--parent',$Decision.parent)
                } else {
                    $Extra += @('--parent',$Decision.winner)
                }
            }
            if ($Decision.drop_cpl -and ($i -eq 4 -or ($i -eq 5 -and $Decision.parent -eq 'm3'))) {
                $Extra += '--no-cpl'
            }
            if (Test-Path -LiteralPath "$Out\resume.pt") { $Extra += '--resume' }
            Invoke-LabModule train.run_ladder --rung $Rung --out $Out --microbatch $Micro --seed 101 --soap-freq 20 --vram-fraction 0.84 --cpu-offload @Extra
        }
    }
    foreach ($Cut in $Cuts) {
        if (-not (Test-Path -LiteralPath "$Out\$Cut\val_rows.json")) {
            Invoke-LabModule train.eval_val_rows "$Out\$Cut" --microbatch 4 --vram-fraction 0.84
        }
    }
    Save-CampaignReport "arm $i validation and paired bootstrap"
    if ($i -eq 2) {
        $Report = Get-Content -Raw -LiteralPath "$Train\session7.json" | ConvertFrom-Json
        $Summary = Get-Content -Raw -LiteralPath "$Out\resumen.json" | ConvertFrom-Json
        if ($Summary.skips -gt 2 -or $Summary.nonfinite -ne 0) { throw 'M1 stability criteria failed' }
        if ($Report.check_m0) {
            $Control = Join-Path $Train 'p30m_arm1_m0_v2'
            if (-not (Test-Path -LiteralPath "$Control\resumen.json")) {
                $Resume = @()
                if (Test-Path -LiteralPath "$Control\resume.pt") { $Resume += '--resume' }
                Invoke-LabModule train.run_ladder --rung p30m_m0 --out $Control --microbatch 8 --seed 101 --soap-freq 20 --vram-fraction 0.84 --cpu-offload @Resume
            }
            Invoke-LabModule train.eval_val_rows "$Control\ck_100" --microbatch 4 --vram-fraction 0.84
            Save-CampaignReport 'AdamW M0 control and paired G2'
            $Report = Get-Content -Raw -LiteralPath "$Train\session7.json" | ConvertFrom-Json
        }
        if (-not $Report.gates.G2) {
            throw 'M1 failed G2 or stability criteria. Later arms remain paused.'
        }
    }
}
Invoke-LabModule train.local_campaign --smoke $Smoke --official
Save-CampaignReport 'final read-only verification and official score'
