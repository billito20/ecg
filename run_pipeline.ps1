# Native programs can emit harmless warnings to stderr on Windows PowerShell.
# Check their exit codes explicitly rather than treating every warning as failure.
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$taskPython = Join-Path $PSScriptRoot '.venv313\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) {
    throw 'Create .venv313 using the README setup commands first.'
}
$env:PYTHONHASHSEED = '42'
$stages = @('ecg.download', 'ecg.prepare', 'ecg.train', 'ecg.evaluate', 'ecg.export', 'ecg.report')
foreach ($stage in $stages) {
    Write-Host "Running $stage"
    & $taskPython -m $stage
    if ($LASTEXITCODE -ne 0) {
        throw "$stage failed with exit code $LASTEXITCODE; resume at that stage after fixing the error."
    }
}
& $taskPython -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Focused checks failed.' }
