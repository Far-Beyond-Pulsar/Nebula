# Build the cluster, run the test against it, remove it. Exits with the test's
# status. Words given are the scenarios to run; none runs all. --cache before
# them adds the shared cache, --cells a large cluster of two cells and a root.
#
#   .\deploy\cluster\run.ps1
#   .\deploy\cluster\run.ps1 kill-leader rustc
#   .\deploy\cluster\run.ps1 --cache --cells

# docker writes its progress to standard error, which must not stop the script.
$ErrorActionPreference = "Continue"
$files = @("-f", (Join-Path $PSScriptRoot "compose.yaml"))
$only = @($args)
while ($only.Count -gt 0 -and $only[0] -in @("--cache", "--cells")) {
    $name = "compose." + $only[0].Substring(2) + ".yaml"
    $files += @("-f", (Join-Path $PSScriptRoot $name))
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
