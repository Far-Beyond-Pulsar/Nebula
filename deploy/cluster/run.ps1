# Build the cluster, run the test against it, remove it. Exits with the test's
# status. Words given are the scenarios to run; none runs all. --cache as the
# first word adds the shared cache.
#
#   .\deploy\cluster\run.ps1
#   .\deploy\cluster\run.ps1 kill-leader rustc
#   .\deploy\cluster\run.ps1 --cache

# docker writes its progress to standard error, which must not stop the script.
$ErrorActionPreference = "Continue"
$files = @("-f", (Join-Path $PSScriptRoot "compose.yaml"))
$only = @($args)
if ($only.Count -gt 0 -and $only[0] -eq "--cache") {
    $files += @("-f", (Join-Path $PSScriptRoot "compose.cache.yaml"))
    $only = @($only | Select-Object -Skip 1)
}
if ($env:NEBULA_BUILD_CA) { $files += @("-f", (Join-Path $PSScriptRoot "compose.proxy.yaml")) }
$before = $env:NEBULA_TEST_ONLY
if ($only.Count -gt 0) { $env:NEBULA_TEST_ONLY = $only -join "," }

docker compose @files down --volumes --remove-orphans 2>&1 | Out-Null
docker compose @files build
$status = 2
if ($LASTEXITCODE -eq 0) {
    docker compose @files run --rm test
    $status = $LASTEXITCODE
    docker compose @files down --volumes --remove-orphans 2>&1 | Out-Null
}
$env:NEBULA_TEST_ONLY = $before
if ($status -eq 0) { Write-Host "cluster test: PASS" } else { Write-Host "cluster test: FAIL ($status)" }
exit $status
