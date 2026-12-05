$ErrorActionPreference = 'Stop'
$NeroRoot = $env:NERO_CONTROL_ROOT
if (-not $NeroRoot) {
    $NeroRoot = Split-Path -Parent $PSScriptRoot
}
$NeroRoot = (Resolve-Path -LiteralPath $NeroRoot).Path
$Python = Join-Path $NeroRoot '.venv-act/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $Python)) {
    throw 'Set NERO_CONTROL_ROOT to the nero_gpt_control checkout with its .venv-act environment.'
}

Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python -m deploy.nero_hardware --nero-root $NeroRoot @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
