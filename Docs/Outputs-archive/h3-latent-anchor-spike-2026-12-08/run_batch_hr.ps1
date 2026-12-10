# Latent anchor spike (2026-12-08): 896x1152 batch, 10 runs in order, then CPU metrics per k0/k1 pair.
# Windows PowerShell 5.1. This file is ASCII only on purpose (5.1 reads a BOM-less .ps1 as ANSI); the two
# reference PNGs (Japanese file names) are found by ASCII wildcards and must match exactly one file each.
#
# From the repo root (unattended):
#   powershell -NoProfile -ExecutionPolicy Bypass -File Docs\Outputs-archive\h3-latent-anchor-spike-2026-12-08\run_batch_hr.ps1
#   ... -DryRun   : passes --dry-run to each run (CPU only), skips pre-flight / GPU checks / metrics.
#
# Outputs:
#   per-run log        outputs\h3-latent-anchor-spike-2026-12-08\logs\<tag>.log (stderr; stdout in <tag>.stdout.log)
#   batch log          outputs\h3-latent-anchor-spike-2026-12-08\logs\batch_hr.log
#   batch summary      Docs\Outputs-archive\h3-latent-anchor-spike-2026-12-08\batch_hr_summary.tsv (.dryrun.tsv for -DryRun)
#   metrics            Docs\Outputs-archive\h3-latent-anchor-spike-2026-12-08\metrics\<pair>\
#
# Rules (supervisor's brief):
#   pre-flight once: GET /api/v1/status; a running/pending job -> abort; idle engine_h3 worker -> POST
#   /api/v1/pipeline/unload and wait for it to exit; then GPU used < 1000 MiB or abort.
#   per run: GPU used < 1000 MiB, else wait up to 5 min, then skip. A failed run -> continue; two consecutive
#   failed (or skipped) runs -> abort the remaining runs.
param([switch]$DryRun)

$ErrorActionPreference = 'Continue'
$Spike = Split-Path -Parent $MyInvocation.MyCommand.Path
$Repo = (Resolve-Path (Join-Path $Spike '..\..\..')).Path
Set-Location $Repo

$Py = Join-Path $Repo '.venv-engine-h3\Scripts\python.exe'
$D = 'Docs\Outputs-archive\h3-latent-anchor-spike-2026-12-08'
$Big = 'outputs\h3-latent-anchor-spike-2026-12-08'
$LoadPayload = 'Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08/load_payload.json'
$Api = 'http://127.0.0.1:18620/api/v1'   # config.yaml server.port; logs\server.log "Starting server on 127.0.0.1:18620"
$GpuLimitMiB = 1000
$GpuWaitSec = 300
$LogDir = Join-Path $Repo "$Big\logs"
New-Item -ItemType Directory -Force $LogDir | Out-Null
$BatchLog = Join-Path $LogDir ($(if ($DryRun) { 'batch_hr.dryrun.log' } else { 'batch_hr.log' }))
$Summary = Join-Path $Repo ("$D\" + $(if ($DryRun) { 'batch_hr_summary.dryrun.tsv' } else { 'batch_hr_summary.tsv' }))

function Write-Batch([string]$msg) {
    $line = '{0} {1}' -f (Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz'), $msg
    Write-Output $line
    Add-Content -Path $BatchLog -Value $line -Encoding UTF8
}

function Add-SummaryRow([string[]]$cols) {
    Add-Content -Path $Summary -Value ($cols -join "`t") -Encoding UTF8
}

function Get-GpuUsedMiB {
    try {
        $out = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
        if ($LASTEXITCODE -ne 0) { return $null }
        $vals = @($out | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object { [int]$_.Trim() })
        if ($vals.Count -eq 0) { return $null }
        return ($vals | Measure-Object -Maximum).Maximum
    } catch { return $null }
}

function Get-H3Workers {
    @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -like 'python*' -and $_.CommandLine -match 'engine_h3\.worker' })
}

function Find-Reference([string]$pattern) {
    $hits = @(Get-ChildItem -Path (Join-Path $Repo 'uploads\H3-latent-anchor-spike') -Filter $pattern -File)
    if ($hits.Count -ne 1) { return $null }
    return $hits[0].FullName
}

function Stop-Batch([string]$why) {
    Write-Batch "ABORT: $why"
    Add-SummaryRow @('ABORT', (Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz'), '', '', $why)
    exit 3
}

# --------------------------------------------------------------------------- #
# runs
# --------------------------------------------------------------------------- #
$Marine = Find-Reference '16-*_00379-2097674512.png'
$Atago = Find-Reference '00-*_00012-1531648481.png'
if (-not (Test-Path $Summary)) { Add-SummaryRow @('tag', 'start', 'end', 'exit', 'note') }
Write-Batch "batch start (DryRun=$DryRun) repo=$Repo"
if (-not $Marine) { Stop-Batch 'Marine reference not found (or not unique) under uploads\H3-latent-anchor-spike' }
if (-not $Atago) { Stop-Batch 'Atago reference not found (or not unique) under uploads\H3-latent-anchor-spike' }

$K1 = @('--mode', 'a', '--k', '1.0', '--clamp', '0.86,1.19')
$K0 = @('--mode', 'none')
$Runs = @(
    @{ tag = 'hr_s0_k0';     mode = $K0; seed = 0;   ref = $null },
    @{ tag = 'hr_s0_k1';     mode = $K1; seed = 0;   ref = $null },
    @{ tag = 'hr_marine_k0'; mode = $K0; seed = 0;   ref = $Marine },
    @{ tag = 'hr_marine_k1'; mode = $K1; seed = 0;   ref = $Marine },
    @{ tag = 'hr_atago_k0';  mode = $K0; seed = 0;   ref = $Atago },
    @{ tag = 'hr_atago_k1';  mode = $K1; seed = 0;   ref = $Atago },
    @{ tag = 'hr_s100_k0';   mode = $K0; seed = 100; ref = $null },
    @{ tag = 'hr_s100_k1';   mode = $K1; seed = 100; ref = $null },
    @{ tag = 'hr_s200_k0';   mode = $K0; seed = 200; ref = $null },
    @{ tag = 'hr_s200_k1';   mode = $K1; seed = 200; ref = $null }
)
$Pairs = @('hr_s0', 'hr_marine', 'hr_atago', 'hr_s100', 'hr_s200')

function Format-Args([string[]]$list) {
    ($list | ForEach-Object { '"' + ($_ -replace '"', '\"') + '"' }) -join ' '
}

function Invoke-Py([string[]]$pyArgs, [string]$logBase) {
    $err = Join-Path $LogDir "$logBase.log"
    $out = Join-Path $LogDir "$logBase.stdout.log"
    $p = Start-Process -FilePath $Py -ArgumentList (Format-Args (@('-I') + $pyArgs)) -NoNewWindow -Wait -PassThru `
        -RedirectStandardError $err -RedirectStandardOutput $out
    return $p.ExitCode
}

# --------------------------------------------------------------------------- #
# pre-flight (once)
# --------------------------------------------------------------------------- #
if (-not $DryRun) {
    $status = $null
    try { $status = Invoke-RestMethod -Method Get -Uri "$Api/status" -TimeoutSec 15 } catch {
        Write-Batch "pre-flight: GET /status failed ($($_.Exception.Message)); treating the backend as not running"
    }
    if ($status) {
        Write-Batch ("pre-flight: status state={0} pipeline_loaded={1} base_model={2} queue running={3} pending={4}" -f `
            $status.state, $status.pipeline_loaded, $status.base_model, $status.queue.running, $status.queue.pending)
        if ([int]$status.queue.running -gt 0 -or [int]$status.queue.pending -gt 0) {
            Stop-Batch "a generation job is running or pending (running=$($status.queue.running) pending=$($status.queue.pending))"
        }
    }
    $workers = Get-H3Workers
    if ($workers.Count -gt 0) {
        Write-Batch ("pre-flight: idle engine_h3 worker(s) pid=" + (($workers | ForEach-Object { $_.ProcessId }) -join ','))
        if (-not $status) { Stop-Batch 'engine_h3 worker exists but the backend is unreachable (cannot unload)' }
        try {
            $r = Invoke-RestMethod -Method Post -Uri "$Api/pipeline/unload" -TimeoutSec 120
            Write-Batch ("pre-flight: POST /pipeline/unload -> " + ($r | ConvertTo-Json -Compress))
        } catch { Stop-Batch "POST /pipeline/unload failed: $($_.Exception.Message)" }
        $deadline = (Get-Date).AddSeconds(120)
        while ((Get-H3Workers).Count -gt 0 -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 3 }
        if ((Get-H3Workers).Count -gt 0) { Stop-Batch 'engine_h3 worker did not exit within 120 s after unload' }
        Write-Batch 'pre-flight: engine_h3 worker exited'
        Start-Sleep -Seconds 5
    }
    $gpu = Get-GpuUsedMiB
    Write-Batch "pre-flight: GPU used = $gpu MiB"
    if ($null -eq $gpu -or $gpu -ge $GpuLimitMiB) { Stop-Batch "GPU used $gpu MiB (need < $GpuLimitMiB)" }
}

# --------------------------------------------------------------------------- #
# the 10 runs
# --------------------------------------------------------------------------- #
$consecutiveFail = 0
$ok = @{}
foreach ($run in $Runs) {
    $tag = $run.tag
    $start = Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz'
    if (-not $DryRun) {
        $gpu = Get-GpuUsedMiB
        $deadline = (Get-Date).AddSeconds($GpuWaitSec)
        while (($null -eq $gpu -or $gpu -ge $GpuLimitMiB) -and (Get-Date) -lt $deadline) {
            Write-Batch "${tag}: GPU used $gpu MiB, waiting"
            Start-Sleep -Seconds 15
            $gpu = Get-GpuUsedMiB
        }
        if ($null -eq $gpu -or $gpu -ge $GpuLimitMiB) {
            Write-Batch "${tag}: SKIP (GPU used $gpu MiB after $GpuWaitSec s)"
            Add-SummaryRow @($tag, $start, (Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz'), 'skipped', "GPU used $gpu MiB")
            $consecutiveFail++
            if ($consecutiveFail -ge 2) { Stop-Batch "two consecutive runs failed or were skipped (last: $tag)" }
            continue
        }
    }
    $a = @("$D\anchor_run.py") + $run.mode + @('--tag', $tag, '--load-payload', $LoadPayload,
        '--width', '896', '--height', '1152', '--seed-offset', [string]$run.seed)
    if ($run.ref) { $a += @('--reference', $run.ref) }
    if ($DryRun) { $a += @('--dry-run') }
    $logBase = $(if ($DryRun) { "$tag.dryrun" } else { $tag })
    Write-Batch "${tag}: start (log $LogDir\$logBase.log)"
    $code = Invoke-Py $a $logBase
    $end = Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz'
    Write-Batch "${tag}: exit $code"
    Add-SummaryRow @($tag, $start, $end, [string]$code, $(if ($run.ref) { "reference=$(Split-Path -Leaf $run.ref)" } else { '' }))
    if ($code -eq 0) { $consecutiveFail = 0; $ok[$tag] = $true } else {
        $consecutiveFail++
        if ($consecutiveFail -ge 2) { Stop-Batch "two consecutive runs failed (last: $tag, exit $code)" }
    }
}

# --------------------------------------------------------------------------- #
# metrics (CPU): each k1 vs its own k0, like metrics/s2a_k1
# --------------------------------------------------------------------------- #
foreach ($pair in $Pairs) {
    $k0 = "${pair}_k0"; $k1 = "${pair}_k1"
    $a = @("$D\anchor_metrics.py", '--name', $pair,
        '--video', "$k0=$Big/runs/$k0/output.mp4", '--video', "$k1=$Big/runs/$k1/output.mp4",
        '--latents', "$k0=$Big/runs/$k0", '--latents', "$k1=$Big/runs/$k1",
        '--runs', "$k0=$D/runs/$k0", '--runs', "$k1=$D/runs/$k1")
    if ($DryRun) {
        Write-Batch ("metrics ${pair}: (dry) would run: $Py -I " + (Format-Args $a))
        continue
    }
    if (-not ($ok[$k0] -and $ok[$k1])) {
        Write-Batch "metrics ${pair}: skipped ($k0 ok=$([bool]$ok[$k0]), $k1 ok=$([bool]$ok[$k1]))"
        Add-SummaryRow @("metrics_$pair", '', '', 'skipped', 'a run of the pair did not finish')
        continue
    }
    $start = Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz'
    # CPU only: anchor_metrics.py hides the GPU itself (CUDA_VISIBLE_DEVICES=-1 when run as a script)
    $code = Invoke-Py $a "metrics_$pair"
    Write-Batch "metrics ${pair}: exit $code"
    Add-SummaryRow @("metrics_$pair", $start, (Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz'), [string]$code, "metrics\$pair\summary.md")
}
Write-Batch 'ALL DONE'
Add-SummaryRow @('ALL DONE', (Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz'), '', '', '')
exit 0
