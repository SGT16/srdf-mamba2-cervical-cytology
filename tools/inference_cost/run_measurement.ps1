param(
    [Parameter(Mandatory=$true)][string]$ProjectRoot,
    [string]$Mapping = "",
    [string]$PythonExe = "python",
    [string]$WslPython = "",
    [switch]$SyntheticInputs,
    [switch]$MaxvitScratch
)
$ErrorActionPreference = "Stop"
$PackageRoot = $PSScriptRoot
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$InventoryOut = Join-Path $PackageRoot ("inventory_" + $Stamp)
$MeasureOut = Join-Path $PackageRoot ("measurement_" + $Stamp)
function To-WSL([string]$Value) {
    if ($Value.StartsWith("/")) { return $Value }
    $Converted = (& wsl.exe -e wslpath -a -u $Value | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or !$Converted) { throw "Cannot map path to WSL: $Value" }
    return $Converted
}
if ($WslPython) {
    $PackageRoot = To-WSL $PackageRoot
    $ProjectRoot = To-WSL $ProjectRoot
    $InventoryOut = To-WSL $InventoryOut
    $MeasureOut = To-WSL $MeasureOut
    if ($Mapping) { $Mapping = To-WSL $Mapping }
}
if (!$Mapping) {
    $ArgsInventory = @("$PackageRoot/inventory.py", "--root", $ProjectRoot, "--protocol", "herlev", "--fold", "0", "--out", $InventoryOut)
    if ($MaxvitScratch) { $ArgsInventory += "--maxvit-scratch" }
    if ($WslPython) { & wsl.exe -e $WslPython @ArgsInventory } else { & $PythonExe @ArgsInventory }
    $ExitInventory = $LASTEXITCODE
    if ($ExitInventory -ne 0) {
        Write-Host "No training was run. Resolve the inventory mapping first. Send inventory_report.zip for review."
        exit $ExitInventory
    }
    $Mapping = $InventoryOut + "/checkpoint_mapping.json"
}
$ArgsMeasure = @("$PackageRoot/measure.py", "run", "--mapping", $Mapping, "--out", $MeasureOut)
if ($MaxvitScratch) { $ArgsMeasure += @("--require-maxvit-initialization", "scratch") }
else { $ArgsMeasure += @("--require-maxvit-initialization", "pretrained") }
if ($SyntheticInputs) { $ArgsMeasure += "--synthetic-inputs" }
if ($WslPython) { & wsl.exe -e $WslPython @ArgsMeasure } else { & $PythonExe @ArgsMeasure }
exit $LASTEXITCODE
