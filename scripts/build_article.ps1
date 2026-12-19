param(
    [ValidateSet('auto','xelatex','tectonic')][string]$Engine = 'auto',
    [ValidateSet('auto','pandoc','mistune')][string]$Converter = 'auto',
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$taskProjectRoot = Split-Path -Parent $PSScriptRoot
$taskPythonCandidates = @(
    (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python310\python.exe'),
    (Join-Path $env:USERPROFILE 'AppData\Local\Programs\Python\Python310\python.exe'),
    (Get-Command python).Source
) | Select-Object -Unique
$taskPythonCommand = $null
foreach ($taskPythonCandidate in $taskPythonCandidates) {
    if (Test-Path -LiteralPath $taskPythonCandidate) {
        & $taskPythonCandidate -c 'import mistune' 2>$null
        if ($LASTEXITCODE -eq 0) { $taskPythonCommand = $taskPythonCandidate; break }
    }
}
if (-not $taskPythonCommand) { throw 'Python with Mistune is required; no usable interpreter was found.' }
$taskArguments = @((Join-Path $PSScriptRoot 'build_article.py'), '--engine', $Engine, '--converter', $Converter)
if ($PrepareOnly) { $taskArguments += '--prepare-only' }
Push-Location -LiteralPath $taskProjectRoot
try {
    & $taskPythonCommand @taskArguments
    if ($LASTEXITCODE -ne 0) { throw "Article build failed with exit code $LASTEXITCODE" }
}
finally { Pop-Location }
