param(
    [ValidateSet("standalone_core", "standalone_progressive", "standalone_ablation")]
    [string]$Profile = "standalone_core",
    [string]$Distro = "Ubuntu-24.04",
    [string]$DataRoot = $env:CERVICAL_DATA_ROOT_WSL,
    [string[]]$Datasets = @(),
    [string[]]$Models = @(),
    [int[]]$Seeds = @(),
    [int[]]$Folds = @(),
    [int]$Epochs = 0,
    [int]$NumWorkers = 0,
    [int]$PrefetchFactor = 0,
    [string]$OutputNamespace = "",
    [switch]$Force,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Convert-ToWslPath([string]$WindowsPath) {
    if ($WindowsPath.StartsWith("/")) {
        return $WindowsPath
    }
    $Resolved = (Resolve-Path -LiteralPath $WindowsPath).Path
    $PathDrive = $Resolved.Substring(0, 1).ToLowerInvariant()
    $PathRelative = $Resolved.Substring(2).Replace("\", "/")
    return "/mnt/$PathDrive$PathRelative"
}

function Quote-BashArg([string]$Value) {
    if ($Value.Contains("'")) {
        throw "Single quotes are not supported in command arguments: $Value"
    }
    return "'$Value'"
}

if (-not $DataRoot) {
    throw "Pass -DataRoot or set CERVICAL_DATA_ROOT_WSL to the dataset root visible in WSL."
}

$WslProjectRoot = Convert-ToWslPath $ProjectRoot
$WslDataRoot = Convert-ToWslPath $DataRoot
$Arguments = @("-u", "scripts/run_profile.py", "--profile", $Profile)
if ($Datasets.Count) { $Arguments += "--datasets"; $Arguments += $Datasets }
if ($Models.Count) { $Arguments += "--models"; $Arguments += $Models }
if ($Seeds.Count) { $Arguments += "--seeds"; $Arguments += ($Seeds | ForEach-Object { "$_" }) }
if ($Folds.Count) { $Arguments += "--folds"; $Arguments += ($Folds | ForEach-Object { "$_" }) }
if ($Epochs -gt 0) { $Arguments += @("--epochs", "$Epochs") }
if ($NumWorkers -gt 0) { $Arguments += @("--num-workers", "$NumWorkers") }
if ($PrefetchFactor -gt 0) { $Arguments += @("--prefetch-factor", "$PrefetchFactor") }
if ($OutputNamespace) { $Arguments += @("--output-namespace", $OutputNamespace) }
if ($Force) { $Arguments += "--force" }
if ($DryRun) { $Arguments += "--dry-run" }

$BashArguments = ($Arguments | ForEach-Object { Quote-BashArg $_ }) -join " "
$LogName = "${Profile}_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
$QuotedProject = Quote-BashArg $WslProjectRoot
$QuotedData = Quote-BashArg $WslDataRoot
$QuotedLog = Quote-BashArg "outputs/v2/logs/$LogName"
$Command = (
    "set -o pipefail; " +
    "cd $QuotedProject; " +
    "test -x .cervicalenv/bin/python || " +
    "{ echo 'Run bash scripts/setup_wsl.sh first.' >&2; exit 2; }; " +
    "test -d $QuotedData || " +
    "{ echo 'Dataset root is not visible in WSL.' >&2; exit 3; }; " +
    "mkdir -p outputs/v2/logs; " +
    "COLUMNS=180 LINES=50 PYTHONUNBUFFERED=1 " +
    "CERVICAL_DATA_ROOT=$QuotedData " +
    ".cervicalenv/bin/python $BashArguments 2>&1 | tee -a $QuotedLog"
)

Write-Host "Profile: $Profile"
Write-Host "Log: $ProjectRoot\outputs\v2\logs\$LogName"
wsl.exe -d $Distro -- bash -lc $Command
if ($LASTEXITCODE -ne 0) {
    throw "Benchmark exited with code $LASTEXITCODE."
}
