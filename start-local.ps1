$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $projectPython)) {
    throw 'Create the project virtual environment first. See README.md.'
}
& $projectPython -m uvicorn src.api:app --host 127.0.0.1 --port 8026
exit $LASTEXITCODE

