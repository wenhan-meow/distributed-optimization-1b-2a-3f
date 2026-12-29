param([switch]$Clean)

$ErrorActionPreference = "Stop"
$reportDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $reportDir
try {
    if ($Clean) {
        latexmk -C
    }
    latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error main.tex
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
    Write-Host "Built $reportDir\main.pdf"
}
finally {
    Pop-Location
}
