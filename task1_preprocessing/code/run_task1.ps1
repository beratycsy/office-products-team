param([string]$PythonExecutable = "python")
$ErrorActionPreference = "Stop"
& $PythonExecutable (Join-Path $PSScriptRoot "task1_preprocessing.py")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $PythonExecutable (Join-Path $PSScriptRoot "create_handoff.py")
exit $LASTEXITCODE
