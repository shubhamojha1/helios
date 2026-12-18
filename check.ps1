# Helios check: format, lint, tests. Run from PowerShell (Git Bash's `link` shadows MSVC link.exe).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

foreach ($step in @(
    @("fmt", "--check"),
    @("clippy", "--all-targets", "--", "-D", "warnings"),
    @("test")
)) {
    & cargo @step
    if ($LASTEXITCODE -ne 0) { Write-Host "CHECK FAILED: cargo $($step -join ' ')"; exit 1 }
}
Write-Host "CHECK PASSED"
