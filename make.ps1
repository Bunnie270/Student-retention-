# Windows equivalent of the Makefile:  .\make.ps1 install | install-optional | test | app | all | experiments | thesis | steps
param([Parameter(Position = 0)][string]$Target = "test")
$ErrorActionPreference = "Stop"
$Py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

switch ($Target) {
    "venv" { py -3.11 -m venv (Join-Path $PSScriptRoot ".venv") }
    "install" {
        if (-not (Test-Path $Py)) { py -3.11 -m venv (Join-Path $PSScriptRoot ".venv") }
        & $Py -m pip install --upgrade pip
        & $Py -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
        & $Py -m pip install -e $PSScriptRoot --no-deps
    }
    "install-optional" { & $Py -m pip install -r (Join-Path $PSScriptRoot "requirements-optional.txt") }
    "test" { & $Py -m pytest; exit $LASTEXITCODE }
    "app" { & $Py -m streamlit run (Join-Path $PSScriptRoot "src\stride\app\main.py") }
    "all" { & $Py -m stride.pipeline; exit $LASTEXITCODE }
    "experiments" { & $Py -m stride.pipeline --experiments --from residual_penalty; exit $LASTEXITCODE }
    "thesis" { & $Py -m stride.eval.thesis; exit $LASTEXITCODE }
    "steps" { & $Py -m stride.pipeline --list --experiments }
    default { Write-Error "Unknown target '$Target'. Use: venv, install, install-optional, test, app, all, experiments, thesis, steps" }
}
