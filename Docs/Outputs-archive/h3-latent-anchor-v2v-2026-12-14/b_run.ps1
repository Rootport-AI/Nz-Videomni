# Latent anchor v2v round-trip experiment (plan 2026-12-14): Stage 2 runner, plan sections 5.1-5.2, 8.3 steps 4-6, 11.2.
# Windows PowerShell 5.1. This file is ASCII only on purpose (5.1 reads a BOM-less .ps1 as ANSI). Prompts and file names
# with Japanese text live in the request JSON files and manifest.json written by b_requests.py (read as UTF-8 here).
#
# From the repo root:
#   powershell -NoProfile -ExecutionPolicy Bypass -File Docs\Outputs-archive\h3-latent-anchor-v2v-2026-12-14\b_run.ps1 -Phase singles
#   powershell -NoProfile -ExecutionPolicy Bypass -File Docs\Outputs-archive\h3-latent-anchor-v2v-2026-12-14\b_run.ps1 -Phase continue
#   ... -DryRun : reads the manifest and the request files and does GET /status only (no POST, no process start,
#                 writes nothing).
#   ... -Force  : continue phase only: run even when stage1\analyze_a.json is missing or says no continuations.
#
# Phases:
#   singles  : LTX 2.5 first (base_model LTX25): unload -> checks -> load -> 3 i2v Singles. Then unload -> checks ->
#              load H3 (e0_load_request + base_model MiniMaxH3) -> 3 H3 i2v Singles. H3 stays loaded.
#   continue : 8 one-clip v2v continuations on H3 (7 + the APEX no-acceleration control), then unload; if this
#              script started the backend, stop that process tree; check nvidia-smi.
#
# Backend rules (11.2):
#   * If a backend already answers on 127.0.0.1:18620 and it is not the one this script started earlier
#     (outputs\...\stage2\backend.json), use it over HTTP and never stop it.
#   * Otherwise start one with run.ps1 and stop only that process tree at the end of the continue phase.
#   * Before each model load: POST /pipeline/unload, wait for the engine worker to exit, nvidia-smi < 1000 MiB and
#     free host RAM back to (baseline - RamSlackGiB). The baseline is free RAM with no model loaded, measured once in
#     the singles phase (kept in backend.json). If it does not recover: restart the backend when it is ours, else stop.
#   * Automatic re-roll (seed + 1, the *.reroll.json request, validated by b_requests.py) ONLY on a mechanical failure:
#     job failed, wrong frame count, an all-black frame, or a run of identical frames (measure.py --stage check).
#     Once. A refused request (HTTP 4xx) is recorded and NOT modified or retried (8.6).
#
# Records: Docs\...\stage2\jobs.tsv (one row per attempt), outputs\...\stage2\ (b_run.log, uploads.json,
# backend.json, filled\*.json = the exact bodies POSTed, inputs\ = ASCII-named copies of the reference images).
param(
    [Parameter(Mandatory = $true)][ValidateSet('singles', 'continue')][string]$Phase,
    [switch]$DryRun,
    [switch]$Force,
    [int]$GpuLimitMiB = 1000,
    [double]$RamSlackGiB = 3.0
)

$ErrorActionPreference = 'Continue'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Repo = (Resolve-Path (Join-Path $Here '..\..\..')).Path
Set-Location $Repo
$FfBin = Join-Path $Repo 'tools\ffmpeg\bin'
if (Test-Path $FfBin) { $env:PATH = "$FfBin;" + $env:PATH }

$Api = 'http://127.0.0.1:18620/api/v1'
$PyH3 = Join-Path $Repo '.venv-engine-h3\Scripts\python.exe'
$Measure = Join-Path $Here 'measure.py'
$Small = Join-Path $Here 'stage2'
$ReqDir = Join-Path $Small 'requests'
$Big = Join-Path $Repo 'outputs\h3-latent-anchor-v2v-2026-12-14\stage2'
$JobsTsv = Join-Path $Small 'jobs.tsv'
$UploadsJson = Join-Path $Big 'uploads.json'
$BackendJson = Join-Path $Big 'backend.json'
$LogFile = Join-Path $Big 'b_run.log'
$AnalyzeA = Join-Path $Here 'stage1\analyze_a.json'
$PollSec = 15

if (-not $DryRun) {
    New-Item -ItemType Directory -Force $Big | Out-Null
    New-Item -ItemType Directory -Force (Join-Path $Big 'filled') | Out-Null
    New-Item -ItemType Directory -Force (Join-Path $Big 'inputs') | Out-Null
}

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
function Write-Log([string]$msg) {
    $line = '{0} [{1}] {2}' -f (Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz'), $Phase, $msg
    Write-Host $line
    if (-not $DryRun) { Add-Content -Path $LogFile -Value $line -Encoding UTF8 }
}

function Stop-Run([string]$why) {
    Write-Log "ABORT: $why"
    exit 3
}

function Read-Utf8([string]$path) {
    return [System.IO.File]::ReadAllText($path, [System.Text.Encoding]::UTF8)
}

function Write-Utf8NoBom([string]$path, [string]$text) {
    $enc = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($path, $text, $enc)
}

function Invoke-Api([string]$method, [string]$path, [string]$jsonFile, [int]$timeoutSec) {
    $tmp = [System.IO.Path]::GetTempFileName()
    $cargs = @('-s', '-S', '-m', "$timeoutSec", '-o', $tmp, '-w', '%{http_code}', '-X', $method)
    if ($jsonFile) { $cargs += @('-H', 'Content-Type: application/json', '--data-binary', "@$jsonFile") }
    $cargs += "$Api$path"
    $code = & curl.exe @cargs
    $body = ''
    if (Test-Path $tmp) {
        $body = Read-Utf8 $tmp
        Remove-Item $tmp -Force
    }
    $obj = $null
    if ($body) { try { $obj = $body | ConvertFrom-Json } catch { $obj = $null } }
    return @{ code = [int]('0' + "$code".Trim()); body = $body; json = $obj }
}

function Invoke-Upload([string]$kind, [string]$file) {
    $tmp = [System.IO.Path]::GetTempFileName()
    $code = & curl.exe -s -S -m 900 -o $tmp -w '%{http_code}' -X POST -F "file=@$file" "$Api/upload/$kind"
    $body = ''
    if (Test-Path $tmp) {
        $body = Read-Utf8 $tmp
        Remove-Item $tmp -Force
    }
    $obj = $null
    if ($body) { try { $obj = $body | ConvertFrom-Json } catch { $obj = $null } }
    return @{ code = [int]('0' + "$code".Trim()); body = $body; json = $obj }
}

function Get-Status {
    $r = Invoke-Api 'GET' '/status' $null 10
    if ($r.code -eq 200) { return $r.json }
    return $null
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

function Get-FreeRamGiB {
    $os = Get-CimInstance Win32_OperatingSystem
    return [math]::Round($os.FreePhysicalMemory / 1MB, 2)
}

function Get-Workers {
    @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -like 'python*' -and $_.CommandLine -match 'engine_h3\.worker|engine25\.worker|engine\.worker' })
}

function Get-Descendants([int]$rootPid) {
    $all = @(Get-CimInstance Win32_Process)
    $result = @()
    $queue = New-Object System.Collections.Queue
    $queue.Enqueue($rootPid)
    while ($queue.Count -gt 0) {
        $p = [int]$queue.Dequeue()
        foreach ($c in ($all | Where-Object { [int]$_.ParentProcessId -eq $p })) {
            $result += $c
            $queue.Enqueue([int]$c.ProcessId)
        }
    }
    return $result
}

function Get-ListenerPid {
    try {
        $c = Get-NetTCPConnection -LocalPort 18620 -State Listen -ErrorAction Stop | Select-Object -First 1
        return [int]$c.OwningProcess
    } catch { return $null }
}

function Read-BackendState {
    if (Test-Path $BackendJson) { return (Read-Utf8 $BackendJson | ConvertFrom-Json) }
    return $null
}

function Save-BackendState($ctx) {
    if ($DryRun) { return }
    $obj = [ordered]@{ own = [bool]$ctx.own; pid = $ctx.pid; ram_baseline_gib = $ctx.ram;
        saved = (Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz') }
    Write-Utf8NoBom $BackendJson ($obj | ConvertTo-Json)
}

function Start-OwnBackend {
    Write-Log 'starting an own backend with run.ps1'
    $p = Start-Process -FilePath 'powershell.exe' -PassThru -WindowStyle Minimized `
        -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $Repo 'run.ps1'))
    $deadline = (Get-Date).AddSeconds(300)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 5
        if (Get-Status) { break }
        if ($p.HasExited) { Stop-Run "run.ps1 exited early (code $($p.ExitCode))" }
    }
    if (-not (Get-Status)) { Stop-Run 'the own backend did not answer within 300 s' }
    Write-Log "own backend up: powershell pid=$($p.Id) listener pid=$(Get-ListenerPid)"
    return [int]$p.Id
}

function Stop-OwnBackend([int]$rootPid) {
    $desc = @(Get-Descendants $rootPid)
    [array]::Reverse($desc)
    foreach ($d in $desc) {
        Write-Log "stopping own process pid=$($d.ProcessId) $($d.Name)"
        try { Stop-Process -Id ([int]$d.ProcessId) -Force -ErrorAction Stop } catch { }
    }
    try { Stop-Process -Id $rootPid -Force -ErrorAction Stop } catch { }
    Start-Sleep -Seconds 5
    if (Get-Status) { Write-Log 'WARNING: port 18620 still answers after stopping the own backend' }
    else { Write-Log 'own backend stopped (port 18620 free)' }
}

function Resolve-Backend {
    $st = Get-Status
    $state = Read-BackendState
    $ram = $null
    if ($state -and $state.ram_baseline_gib) { $ram = [double]$state.ram_baseline_gib }
    if ($st) {
        $own = $false
        $procId = $null
        if ($state -and $state.own -and $state.pid) {
            $lp = Get-ListenerPid
            $hit = @(Get-Descendants ([int]$state.pid) | Where-Object { [int]$_.ProcessId -eq $lp })
            if ($lp -and $hit.Count -gt 0) { $own = $true; $procId = [int]$state.pid }
        }
        Write-Log ("backend answers: state={0} loaded={1} base={2} running={3} pending={4} own={5}" -f `
            $st.state, $st.pipeline_loaded, $st.base_model, $st.queue.running, $st.queue.pending, $own)
        if ([int]$st.queue.running -gt 0 -or [int]$st.queue.pending -gt 0) {
            Stop-Run "a job is running or pending on the backend (running=$($st.queue.running) pending=$($st.queue.pending))"
        }
        return @{ own = $own; pid = $procId; ram = $ram; status = $st }
    }
    if ($DryRun) {
        Write-Log 'backend: not running (a real run would start one with run.ps1)'
        return @{ own = $false; pid = $null; ram = $ram; status = $null }
    }
    $procId = Start-OwnBackend
    $ctx = @{ own = $true; pid = $procId; ram = $ram; status = (Get-Status) }
    Save-BackendState $ctx
    return $ctx
}

function Wait-WorkersGone([int]$sec) {
    $deadline = (Get-Date).AddSeconds($sec)
    while ((Get-Workers).Count -gt 0 -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 3 }
    return ((Get-Workers).Count -eq 0)
}

function Wait-GpuFree([int]$sec) {
    $deadline = (Get-Date).AddSeconds($sec)
    $gpu = Get-GpuUsedMiB
    while (($null -eq $gpu -or $gpu -ge $GpuLimitMiB) -and (Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 10
        $gpu = Get-GpuUsedMiB
    }
    return $gpu
}

function Invoke-UnloadAndCheck($ctx) {
    $r = Invoke-Api 'POST' '/pipeline/unload' $null 600
    Write-Log "POST /pipeline/unload -> $($r.code) $($r.body)"
    if ($r.code -ne 200) { return $false }
    if (-not (Wait-WorkersGone 180)) { Write-Log 'engine worker did not exit within 180 s'; return $false }
    Start-Sleep -Seconds 5
    $gpu = Wait-GpuFree 300
    Write-Log "after unload: GPU used = $gpu MiB"
    if ($null -eq $gpu -or $gpu -ge $GpuLimitMiB) { return $false }
    if ($null -eq $ctx.ram) {
        $ctx.ram = Get-FreeRamGiB
        Write-Log "free host RAM baseline (no model loaded) = $($ctx.ram) GiB"
        Save-BackendState $ctx
        return $true
    }
    $need = [double]$ctx.ram - $RamSlackGiB
    $deadline = (Get-Date).AddSeconds(180)
    $free = Get-FreeRamGiB
    while ($free -lt $need -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 10; $free = Get-FreeRamGiB }
    Write-Log "free host RAM = $free GiB (need >= $need = baseline $($ctx.ram) - $RamSlackGiB)"
    return ($free -ge $need)
}

function Invoke-Load([string]$group, $ctx) {
    $file = Join-Path $ReqDir ($Manifest.load.$group)
    $ok = $false
    for ($try = 1; $try -le 2; $try++) {
        if (Invoke-UnloadAndCheck $ctx) { $ok = $true; break }
        if ($try -eq 2) { break }
        if (-not $ctx.own) { Stop-Run 'GPU / RAM did not recover after unload, and the backend is not ours (not restarting it)' }
        Write-Log 'GPU / RAM did not recover: restarting the own backend (8.3 step 4)'
        Stop-OwnBackend $ctx.pid
        $ctx.pid = Start-OwnBackend
        Save-BackendState $ctx
    }
    if (-not $ok) { Stop-Run 'GPU / RAM did not recover after unload (twice)' }
    Write-Log ("POST /pipeline/load {0}: {1}" -f $group, (Read-Utf8 $file).Trim())
    $r = Invoke-Api 'POST' '/pipeline/load' $file 1800
    Write-Log "load -> $($r.code) $($r.body)"
    if ($r.code -ne 200) { Stop-Run "model load failed ($group): $($r.code) $($r.body)" }
    $deadline = (Get-Date).AddMinutes(20)
    $st = Get-Status
    while (($null -eq $st -or $st.state -ne 'ready') -and (Get-Date) -lt $deadline) {
        if ($st -and $st.state -eq 'error') { Stop-Run "pipeline state error after load ($group)" }
        Start-Sleep -Seconds 5
        $st = Get-Status
    }
    $want = (Read-Utf8 $file | ConvertFrom-Json).base_model
    if ($null -eq $st -or $st.state -ne 'ready' -or $st.base_model -ne $want) {
        Stop-Run "pipeline not ready with base_model $want after load (state=$($st.state) base=$($st.base_model))"
    }
    Write-Log "loaded: base_model=$($st.base_model) state=$($st.state) GPU=$(Get-GpuUsedMiB) MiB free RAM=$(Get-FreeRamGiB) GiB"
}

function Read-Uploads {
    $map = @{}
    if (Test-Path $UploadsJson) {
        $o = Read-Utf8 $UploadsJson | ConvertFrom-Json
        foreach ($p in $o.PSObject.Properties) { $map[$p.Name] = [string]$p.Value }
    }
    return $map
}

function Save-Uploads($map) {
    if ($DryRun) { return }
    $o = [ordered]@{}
    foreach ($k in ($map.Keys | Sort-Object)) { $o[$k] = $map[$k] }
    Write-Utf8NoBom $UploadsJson ($o | ConvertTo-Json)
}

function Add-JobRow([string[]]$cols) {
    if ($DryRun) { return }
    if (-not (Test-Path $JobsTsv)) {
        Add-Content -Path $JobsTsv -Encoding UTF8 -Value ((@('time_start', 'time_end', 'phase', 'name', 'attempt',
            'seed', 'job_id', 'status', 'frames', 'black_frames', 'max_identical_run', 'mech_ok', 'output', 'note')) -join "`t")
    }
    Add-Content -Path $JobsTsv -Encoding UTF8 -Value (($cols | ForEach-Object { ("$_" -replace "[`t`r`n]", ' ') }) -join "`t")
}

function Invoke-MechCheck([string]$mp4, [int]$frames) {
    $out = Join-Path $Big 'check.stdout.tmp'
    $err = Join-Path $Big 'check.stderr.tmp'
    $p = Start-Process -FilePath $PyH3 -NoNewWindow -Wait -PassThru -RedirectStandardOutput $out -RedirectStandardError $err `
        -ArgumentList @('-I', '-B', "`"$Measure`"", '--stage', 'check', '--mp4', "`"$mp4`"", '--expect-frames', "$frames")
    $txt = ''
    if (Test-Path $out) { $txt = (Read-Utf8 $out).Trim() }
    try { return ($txt | ConvertFrom-Json) } catch { Write-Log "mechanical check: unreadable output: $txt"; return $null }
}

function Resolve-OutPath([string]$p) {
    if ([System.IO.Path]::IsPathRooted($p)) { return $p }
    return (Join-Path $Repo ($p -replace '/', '\'))
}

function Invoke-Job($job, $uploads) {
    $attempts = @(
        @{ n = 1; file = [string]$job.request; seed = [long]$job.seed },
        @{ n = 2; file = [string]$job.reroll; seed = [long]$job.reroll_seed })
    foreach ($a in $attempts) {
        $text = Read-Utf8 (Join-Path $ReqDir $a.file)
        if ($DryRun) {
            $miss = @($job.placeholders | Where-Object { -not $text.Contains($_) })
            Write-Log ("DRY: would POST {0} {1} seed={2} frames={3} placeholders={4} (missing in file: {5})" -f $job.endpoint,
                $a.file, $a.seed, $job.expect_frames, ($job.placeholders -join ','), ($miss -join ','))
            if ($a.n -eq 1) { continue } else { return $null }
        }
        foreach ($ph in $job.placeholders) {
            if (-not $uploads.ContainsKey($ph)) {
                Write-Log "$($job.name): no upload for $ph (skipped)"
                Add-JobRow @((Get-Date -Format 's'), (Get-Date -Format 's'), $Phase, $job.name, $a.n, $a.seed, '', 'skipped',
                    '', '', '', '0', '', "no upload for $ph")
                return $null
            }
            $text = $text.Replace($ph, $uploads[$ph])
        }
        if ($text -match '"__[A-Z0-9_]+__"') { Stop-Run "unfilled placeholder in $($a.file)" }
        $filled = Join-Path $Big ('filled\{0}.a{1}.json' -f $job.name, $a.n)
        Write-Utf8NoBom $filled $text
        $t0 = Get-Date -Format 's'
        $r = Invoke-Api 'POST' $job.endpoint $filled 120
        if ($r.code -ne 202 -and $r.code -ne 200) {
            Write-Log "$($job.name) attempt $($a.n): request refused HTTP $($r.code): $($r.body)"
            Add-JobRow @($t0, (Get-Date -Format 's'), $Phase, $job.name, $a.n, $a.seed, '', 'refused', '', '', '', '0', '',
                "HTTP $($r.code) $($r.body)")
            return $null
        }
        $jobId = [string]$r.json.job_id
        Write-Log "$($job.name) attempt $($a.n): job $jobId submitted (seed $($a.seed))"
        $deadline = (Get-Date).AddMinutes([int]$job.timeout_min)
        $js = $null
        while ((Get-Date) -lt $deadline) {
            Start-Sleep -Seconds $PollSec
            $q = Invoke-Api 'GET' "/jobs/$jobId" $null 30
            if ($q.code -ne 200) { continue }
            $js = $q.json
            if ($js.status -in @('completed', 'failed', 'cancelled')) { break }
        }
        if ($null -eq $js -or $js.status -notin @('completed', 'failed', 'cancelled')) {
            Add-JobRow @($t0, (Get-Date -Format 's'), $Phase, $job.name, $a.n, $a.seed, $jobId, 'timeout', '', '', '', '0', '',
                "no end within $($job.timeout_min) min")
            Stop-Run "$($job.name): job $jobId did not finish within $($job.timeout_min) min"
        }
        if ($js.status -ne 'completed') {
            Write-Log "$($job.name) attempt $($a.n): job $jobId $($js.status): $($js.error)"
            Add-JobRow @($t0, (Get-Date -Format 's'), $Phase, $job.name, $a.n, $a.seed, $jobId, [string]$js.status, '', '', '',
                '0', '', [string]$js.error)
            continue
        }
        $mp4 = Resolve-OutPath ([string]$js.result.output_path)
        $chk = Invoke-MechCheck $mp4 ([int]$job.expect_frames)
        $okFlag = ($null -ne $chk -and $chk.ok)
        $note = ''
        if ($null -ne $chk) { $note = ('gen {0}s y_mean {1}..{2}' -f $js.result.generation_time_seconds, $chk.y_mean_min, $chk.y_mean_max) }
        Add-JobRow @($t0, (Get-Date -Format 's'), $Phase, $job.name, $a.n, $a.seed, $jobId, 'completed', $chk.frames,
            $chk.black_frames, $chk.max_identical_run, $(if ($okFlag) { '1' } else { '0' }), ($mp4.Replace($Repo + '\', '') -replace '\\', '/'), $note)
        Write-Log ("{0} attempt {1}: job {2} completed, frames={3}/{4} black={5} identical_run={6} ok={7}" -f $job.name, $a.n,
            $jobId, $chk.frames, $job.expect_frames, $chk.black_frames, $chk.max_identical_run, $okFlag)
        if ($okFlag) { return $mp4 }
        Write-Log "$($job.name): mechanical failure -> re-roll once with seed + 1 (11.2)"
    }
    return $null
}

function Get-Accepted {
    $acc = @{}
    if (-not (Test-Path $JobsTsv)) { return $acc }
    foreach ($row in (Import-Csv -Path $JobsTsv -Delimiter "`t" -Encoding UTF8)) {
        if ($row.status -eq 'completed' -and $row.mech_ok -eq '1') { $acc[$row.name] = $row }
    }
    return $acc
}

# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
$ManifestPath = Join-Path $ReqDir 'manifest.json'
if (-not (Test-Path $ManifestPath)) { Stop-Run "manifest not found: $ManifestPath (run b_requests.py first)" }
$Manifest = Read-Utf8 $ManifestPath | ConvertFrom-Json
$Jobs = @($Manifest.jobs | Where-Object { $_.phase -eq $Phase })
foreach ($j in $Jobs) {
    foreach ($f in @($j.request, $j.reroll)) {
        if (-not (Test-Path (Join-Path $ReqDir $f))) { Stop-Run "request file missing: $f" }
    }
}
Write-Log ("start: phase={0} jobs={1} DryRun={2} repo={3}" -f $Phase, (($Jobs | ForEach-Object { $_.name }) -join ','), $DryRun, $Repo)

if ($Phase -eq 'continue') {
    if (Test-Path $AnalyzeA) {
        $va = Read-Utf8 $AnalyzeA | ConvertFrom-Json
        Write-Log "Stage 1: main=$($va.main.verdict) row=$($va.D1_row) continuations_allowed=$($va.stage2_continuations_allowed)"
        if (-not $va.stage2_continuations_allowed -and -not $Force) {
            Stop-Run 'Stage 1 says no continuations (P1 R_mu max > 0.5, 11.2). Use -Force only on the supervisor''s word'
        }
    } elseif (-not $Force) {
        Stop-Run "Stage 1 analysis not found ($AnalyzeA): run measure.py --stage a and analyze.py --stage a first"
    }
}

$ctx = Resolve-Backend
$uploads = Read-Uploads
$groupLoaded = $null
if ($ctx.status -and $ctx.status.pipeline_loaded -and $ctx.status.state -eq 'ready') { $groupLoaded = $ctx.status.base_model }

if ($Phase -eq 'singles') {
    # reference images: ASCII-named copies, uploaded once (any base model reads the same image store)
    foreach ($p in $Manifest.uploads.images.PSObject.Properties) {
        $img = $p.Value
        if ($uploads.ContainsKey($img.placeholder)) { continue }
        $src = Join-Path $Repo ($img.file -replace '/', '\')
        if (-not (Test-Path -LiteralPath $src)) { Stop-Run "reference image missing: $($img.file)" }
        if ($DryRun) { Write-Log "DRY: would upload image $($img.file) as $($img.ascii_name)"; continue }
        $copy = Join-Path $Big ('inputs\' + $img.ascii_name)
        Copy-Item -LiteralPath $src -Destination $copy -Force
        $r = Invoke-Upload 'image' $copy
        if ($r.code -ne 200) { Stop-Run "image upload failed ($($img.ascii_name)): $($r.code) $($r.body)" }
        $uploads[$img.placeholder] = [string]$r.json.image_id
        Write-Log "uploaded $($img.ascii_name) -> image_id $($r.json.image_id) ($($r.json.width)x$($r.json.height))"
        Save-Uploads $uploads
    }
    foreach ($group in @('ltx25', 'h3')) {
        $gj = @($Jobs | Where-Object { $_.group -eq $group })
        if ($gj.Count -eq 0) { continue }
        if ($DryRun) { Write-Log "DRY: would unload, check, and load $group"; foreach ($j in $gj) { Invoke-Job $j $uploads | Out-Null }; continue }
        Invoke-Load $group $ctx
        foreach ($j in $gj) {
            $res = Invoke-Job $j $uploads
            if ($null -eq $res) { Write-Log "$($j.name): no accepted output (see jobs.tsv)" }
        }
    }
    if (-not $DryRun) {
        $acc = Get-Accepted
        $lines = @('# Stage 2 materials for the owner''s review (plan 7: required, about 5-6 min)', '',
            'Paths only. Open them from the repo root. "pending owner review" until the owner accepts them (11.2).', '')
        foreach ($j in $Jobs) {
            if ($acc.ContainsKey($j.name)) { $lines += ('- {0}: {1} (job {2}, seed {3})' -f $j.name, $acc[$j.name].output, $acc[$j.name].job_id, $acc[$j.name].seed) }
            else { $lines += ('- {0}: NO accepted output' -f $j.name) }
        }
        $lines += '- APEX: uploads/H3-latent-anchor-spike/APEX-live.mp4 (check the last 20 s for a cut or a large overlay)'
        Write-Utf8NoBom (Join-Path $Small 'owner_review_singles.md') (($lines -join "`r`n") + "`r`n")
        Write-Log 'singles done; H3 stays loaded (8.3 step 4). Owner review list: stage2\owner_review_singles.md'
    }
    exit 0
}

# ---- continue ----
$acc = Get-Accepted
foreach ($p in $Manifest.uploads.videos.PSObject.Properties) {
    $ph = $p.Name
    $v = $p.Value
    if ($uploads.ContainsKey($ph)) { continue }
    if ($v.from_job) {
        if (-not $acc.ContainsKey($v.from_job)) { Write-Log "material $($v.from_job) has no accepted output: $ph not uploaded"; continue }
        $file = Resolve-OutPath $acc[$v.from_job].output
    } else {
        $file = Join-Path $Repo ($v.file -replace '/', '\')
    }
    if (-not (Test-Path -LiteralPath $file)) { Write-Log "material file missing: $file"; continue }
    if ($DryRun) { Write-Log "DRY: would upload video $file for $ph"; continue }
    $r = Invoke-Upload 'video' $file
    if ($r.code -ne 200) { Stop-Run "video upload failed ($file): $($r.code) $($r.body)" }
    $uploads[$ph] = [string]$r.json.video_id
    Write-Log "uploaded $file -> video_id $($r.json.video_id) ($($r.json.size_bytes) bytes)"
    Save-Uploads $uploads
}
if (-not $DryRun) {
    $st = Get-Status
    $want = (Read-Utf8 (Join-Path $ReqDir $Manifest.load.h3) | ConvertFrom-Json)
    $tf = $null
    try { $m = Invoke-Api 'GET' '/models' $null 30; $tf = $m.json.active.transformer } catch { $tf = $null }
    if (-not ($st -and $st.state -eq 'ready' -and $st.base_model -eq $want.base_model)) {
        Write-Log "H3 is not loaded (state=$($st.state) base=$($st.base_model)): loading it"
        Invoke-Load 'h3' $ctx
    } else {
        Write-Log "H3 already loaded (base=$($st.base_model), GET /models active.transformer=$tf)"
    }
}
foreach ($j in $Jobs) {
    $res = Invoke-Job $j $uploads
    if ($null -eq $res -and -not $DryRun) { Write-Log "$($j.name): no accepted output (see jobs.tsv)" }
}
if ($DryRun) { exit 0 }
$r = Invoke-Api 'POST' '/pipeline/unload' $null 600
Write-Log "final POST /pipeline/unload -> $($r.code) $($r.body)"
if (-not (Wait-WorkersGone 180)) { Write-Log 'WARNING: engine worker still alive 180 s after the final unload' }
if ($ctx.own) { Stop-OwnBackend $ctx.pid } else { Write-Log 'backend is not ours: left running (11.2)' }
$gpu = Wait-GpuFree 300
Write-Log "end: GPU used = $gpu MiB (need < $GpuLimitMiB)"
exit 0
