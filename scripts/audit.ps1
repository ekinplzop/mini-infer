# Mini-Infer audit script (reviewer side). ASCII-only on purpose (PowerShell 5.1 encoding).
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/audit.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/audit.ps1 -Since review-0     # also diff-check tests since a tag
#   powershell -ExecutionPolicy Bypass -File scripts/audit.ps1 -SkipBuild
param(
    [string]$BuildDir = "build/audit",
    [string]$Since = "",
    [switch]$SkipBuild,
    [int]$TestTimeoutSec = 900
)

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$summary = New-Object System.Collections.Generic.List[object]
function Section([string]$t) { Write-Host ""; Write-Host "==== $t ====" -ForegroundColor Cyan }
function Add-Result([string]$check, [string]$status, [string]$detail) {
    $summary.Add([pscustomobject]@{ Check = $check; Status = $status; Detail = $detail })
    $color = switch ($status) { 'PASS' { 'Green' } 'FAIL' { 'Red' } 'WARN' { 'Yellow' } default { 'Gray' } }
    Write-Host ("[{0}] {1} - {2}" -f $status, $check, $detail) -ForegroundColor $color
}
function Run-Logged([string]$cmdline, [string]$log) {
    cmd /c "$cmdline > `"$log`" 2>&1"
    return $LASTEXITCODE
}

# ---------------------------------------------------------------- Git
Section "Git"
cmd /c "git rev-parse HEAD >nul 2>&1"
$hasCommits = ($LASTEXITCODE -eq 0)
if ($hasCommits) {
    git log --oneline --decorate -15
    $tags = @(git tag --list)
    $phaseTags = @($tags | Where-Object { $_ -like 'phase-*' })
    Add-Result "git.history" "PASS" ("{0} commits, phase tags: {1}" -f (git rev-list --count HEAD), ($(if ($phaseTags.Count) { $phaseTags -join ',' } else { 'none' })))
} else {
    Add-Result "git.history" "FAIL" "no commits yet"
}
$dirty = @(git status --porcelain)
if ($dirty.Count -gt 0) { Add-Result "git.worktree" "WARN" ("{0} uncommitted paths" -f $dirty.Count) }
else { Add-Result "git.worktree" "PASS" "clean" }

# ---------------------------------------------------------------- CMake source references
Section "CMake source references"
$cm = Get-Content CMakeLists.txt -Raw
$refs = [regex]::Matches($cm, '[\w/\.\-]+\.(cpp|cc|cu|c)\b') | ForEach-Object { $_.Value } | Sort-Object -Unique
$missing = @($refs | Where-Object { -not (Test-Path $_) })
if ($missing.Count -eq 0) { Add-Result "cmake.sources" "PASS" ("{0} sources all present" -f $refs.Count) }
else { Add-Result "cmake.sources" "FAIL" ("missing: " + ($missing -join ', ')) }

# ---------------------------------------------------------------- Build
$buildOk = $false
if (-not $SkipBuild) {
    Section "Build (Ninja, Release)"
    $cfgLog = Join-Path $BuildDir "configure.log"
    $bldLog = Join-Path $BuildDir "build.log"
    $rc = Run-Logged "cmake -S . -B $BuildDir -G Ninja -DCMAKE_BUILD_TYPE=Release" $cfgLog
    if ($rc -ne 0) {
        Get-Content $cfgLog | Select-String -Pattern 'Error|error' | Select-Object -First 15 | ForEach-Object { Write-Host $_ }
        Add-Result "build.configure" "FAIL" "see $cfgLog"
    } else {
        Add-Result "build.configure" "PASS" "ok"
        $rc = Run-Logged "cmake --build $BuildDir -j" $bldLog
        $warn = @(Select-String -Path $bldLog -Pattern 'warning' -SimpleMatch).Count
        if ($rc -ne 0) {
            Select-String -Path $bldLog -Pattern 'error' | Select-Object -First 20 | ForEach-Object { Write-Host $_.Line }
            Add-Result "build.compile" "FAIL" "see $bldLog"
        } else {
            $buildOk = $true
            Add-Result "build.compile" $(if ($warn -gt 0) { 'WARN' } else { 'PASS' }) ("ok, {0} warning lines" -f $warn)
        }
    }
}

# ---------------------------------------------------------------- Unit tests
Section "Unit tests"
$testExe = Join-Path $BuildDir "mini_infer_tests.exe"
if (Test-Path $testExe) {
    $tlog = Join-Path $BuildDir "tests.log"
    $p = Start-Process -FilePath $testExe -NoNewWindow -PassThru -RedirectStandardOutput $tlog -RedirectStandardError "$tlog.err"
    $null = $p.Handle  # cache handle, otherwise ExitCode is empty in PS 5.1
    if (-not $p.WaitForExit($TestTimeoutSec * 1000)) { $p.Kill(); Add-Result "tests.unit" "FAIL" "timeout" }
    else {
        Get-Content $tlog -Tail 25 | ForEach-Object { Write-Host $_ }
        if ($p.ExitCode -eq 0) { Add-Result "tests.unit" "PASS" "exit 0" } else { Add-Result "tests.unit" "FAIL" ("exit {0}, see {1}" -f $p.ExitCode, $tlog) }
    }
} else { Add-Result "tests.unit" "FAIL" "test binary not built" }

# ---------------------------------------------------------------- Golden (real model vs HF)
Section "Golden comparison vs HuggingFace"
if (Test-Path "tools/compare_golden.py") {
    $glog = Join-Path $BuildDir "golden.log"
    $rc = Run-Logged "python tools/compare_golden.py" $glog
    Get-Content $glog -Tail 25 | ForEach-Object { Write-Host $_ }
    Add-Result "golden.hf" $(if ($rc -eq 0) { 'PASS' } else { 'FAIL' }) "exit $rc, see $glog"
} else { Add-Result "golden.hf" "TODO" "tools/compare_golden.py not present (Phase 3 gate)" }

if (Test-Path "tools/tokenizer_cases.py") {
    $klog = Join-Path $BuildDir "tokenizer.log"
    $rc = Run-Logged "python tools/tokenizer_cases.py --check" $klog
    Get-Content $klog -Tail 10 | ForEach-Object { Write-Host $_ }
    Add-Result "golden.tokenizer" $(if ($rc -eq 0) { 'PASS' } else { 'FAIL' }) "exit $rc"
} else { Add-Result "golden.tokenizer" "TODO" "tools/tokenizer_cases.py not present (Phase 4 gate)" }

if (Test-Path "tools/verify_phase6.py") {
    if (Test-Path "build/bench_phase6.json") {
        $p6log = Join-Path $BuildDir "phase6.log"
        $rc = Run-Logged "python tools/verify_phase6.py --check-only" $p6log
        Get-Content $p6log -Tail 12 | ForEach-Object { Write-Host $_ }
        Add-Result "golden.phase6" $(if ($rc -eq 0) { 'PASS' } else { 'FAIL' }) "exit $rc, see $p6log"
    } else {
        Add-Result "golden.phase6" "INFO" "build/bench_phase6.json not generated (run python tools/verify_phase6.py)"
    }
}

# ---------------------------------------------------------------- Red flags
Section "Red-flag scan"
$goldenPassed = @($summary | Where-Object { $_.Check -eq 'golden.hf' -and $_.Status -eq 'PASS' }).Count -gt 0
$claimFiles = @('README.md') + @(Get-ChildItem docs -Filter *.md -ErrorAction SilentlyContinue | Where-Object { $_.FullName -notmatch 'ROADMAP|reviews' } | ForEach-Object { $_.FullName })
$claims = @($claimFiles | Where-Object { Test-Path $_ } | ForEach-Object { Select-String -Path $_ -Pattern 'Real Qwen|Qwen2\.5-0\.5B|tok/s' })
if ($claims.Count -gt 0 -and -not $goldenPassed) {
    Add-Result "claims.unverified" "FAIL" ("{0} real-model/perf claims in README/docs but HF golden not passing" -f $claims.Count)
} else { Add-Result "claims.unverified" "PASS" "claims consistent with golden status" }
$synthBench = @(Get-ChildItem benchmarks -Recurse -Include *.cpp -ErrorAction SilentlyContinue | Select-String -Pattern 'create_synthetic')
if ($synthBench.Count) { Add-Result "bench.synthetic" "WARN" ("{0} benchmark sites use synthetic weights" -f $synthBench.Count) }
$hotDirs = @('src/model', 'src/engine', 'src/kv_cache', 'src/ops') | Where-Object { Test-Path $_ }
$vecHits = @()
if ($hotDirs.Count) { $vecHits = @(Get-ChildItem $hotDirs -Recurse -Include *.cpp | Select-String -Pattern 'std::vector<[^>]*>\s+\w+(\(|;)|\.resize\(|\bnew\s+\w') }
Add-Result "zero-alloc.static" $(if ($vecHits.Count -gt 0) { 'WARN' } else { 'PASS' }) ("{0} heap-alloc sites in hot dirs (must be outside decode loop)" -f $vecHits.Count)

$fallback = @()
foreach ($f in @('src/ops/avx2_kernels.cpp', 'src/ops/quant_kernels.cpp')) {
    if (Test-Path $f) { $fallback += @(Select-String -Path $f -Pattern '_naive\(') }
}
Add-Result "simd.silent-fallback" $(if ($fallback.Count) { 'WARN' } else { 'PASS' }) ("{0} calls to *_naive inside SIMD files" -f $fallback.Count)

$todo = @(Get-ChildItem src, include -Recurse -Include *.cpp, *.h, *.cu -ErrorAction SilentlyContinue | Select-String -Pattern 'TODO|FIXME|HACK|stub')
Add-Result "code.todo" "INFO" ("{0} TODO/FIXME/stub markers" -f $todo.Count)

if (Test-Path "docs/PROGRESS.md") {
    $age = (New-TimeSpan -Start (Get-Item docs/PROGRESS.md).LastWriteTime -End (Get-Date)).TotalHours
    Add-Result "docs.progress" "PASS" ("updated {0:N1} h ago" -f $age)
} else { Add-Result "docs.progress" "WARN" "docs/PROGRESS.md missing" }

# Local absolute drive URI hygiene check (excludes docs/reviews/*)
$localPathHits = @()
if ($hasCommits) {
    $trackedFiles = @(git ls-files | Where-Object { $_ -notlike 'docs/reviews/*' })
    foreach ($tf in $trackedFiles) {
        if (Test-Path $tf) {
            $m = @(Select-String -Path $tf -Pattern 'file:///[a-zA-Z]:/' -ErrorAction SilentlyContinue)
            if ($m.Count -gt 0) { $localPathHits += $m }
        }
    }
}
if ($localPathHits.Count -gt 0) {
    Add-Result "docs.local-paths" "FAIL" ("{0} local file:/// drive URIs found outside docs/reviews/" -f $localPathHits.Count)
} else {
    Add-Result "docs.local-paths" "PASS" "0 local drive URIs in tracked files"
}

if ($Since -and $hasCommits) {
    Section "Test integrity since $Since"
    $diff = git diff "$Since..HEAD" -- tests
    $removedChecks = @($diff | Where-Object { $_ -match '^-[^-].*(CHECK|EXPECT|ASSERT|assert)' }).Count
    $tolChanges = @($diff | Where-Object { $_ -match '^[+-][^+-].*\b\d(\.\d+)?e-\d+' }).Count
    $deleted = @(git diff --diff-filter=D --name-only "$Since..HEAD" -- tests).Count
    $st = if ($removedChecks -or $deleted) { 'WARN' } else { 'PASS' }
    Add-Result "tests.integrity" $st ("removed assertions: {0}, tolerance lines changed: {1}, deleted test files: {2}" -f $removedChecks, $tolChanges, $deleted)
}

# ---------------------------------------------------------------- Summary
Section "Summary"
$summary | Format-Table -AutoSize | Out-String -Width 200 | Write-Host
$report = Join-Path $BuildDir "audit-report.txt"
"Mini-Infer audit @ $(Get-Date -Format s)  HEAD=$(if ($hasCommits) { git rev-parse --short HEAD } else { 'none' })" | Out-File $report -Encoding utf8
$summary | Format-Table -AutoSize | Out-String -Width 200 | Out-File $report -Append -Encoding utf8
Write-Host "Report written to $report"
if (@($summary | Where-Object Status -eq 'FAIL').Count -gt 0) { exit 1 } else { exit 0 }
