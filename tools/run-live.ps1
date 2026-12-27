$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (-not $env:COMPOSE_PROJECT_NAME) { $env:COMPOSE_PROJECT_NAME = "enterprise-agent-v3-verify" }
$evidence = "reports/live-evidence"
if (Test-Path $evidence) {
    throw "reports/live-evidence already exists. Move it aside or use a fresh extraction. Existing evidence was not overwritten."
}
New-Item -ItemType Directory -Path $evidence | Out-Null

function Invoke-ComposeChecked {
    param([string[]]$ComposeArgs)
    & docker compose @ComposeArgs
    if ($LASTEXITCODE -ne 0) { throw "docker compose failed: $($ComposeArgs -join ' ')" }
}

Invoke-ComposeChecked -ComposeArgs @("config", "--quiet")
Invoke-ComposeChecked -ComposeArgs @("up", "--build", "-d")
Invoke-ComposeChecked -ComposeArgs @("ps", "-a")
$ready = $false
for ($i = 0; $i -lt 45; $i++) {
    try {
        $port = 8000
        if ($env:KB_PORT) { $port = $env:KB_PORT }
        elseif (Test-Path .env) {
            $match = Select-String -Path .env -Pattern '^KB_PORT=([0-9]+)$' | Select-Object -First 1
            if ($match) { $port = $match.Matches[0].Groups[1].Value }
        }
        $h = Invoke-RestMethod "http://127.0.0.1:$port/health" -TimeoutSec 3
        $ready = $h.status -eq "ready" -and $h.backend -eq "postgresql-pgvector" -and $h.state -eq "redis" -and $h.runtime -eq "langgraph"
        if ($ready) { break }
    } catch {}
    Start-Sleep -Seconds 2
}
if (-not $ready) { throw "Full stack is not ready. See docker compose ps -a and docker compose logs --tail 100 postgres seed api." }

Invoke-ComposeChecked -ComposeArgs @("exec", "-T", "api", "sh", "-c", "python -m enterprise_kb.storage_smoke > /tmp/storage-smoke.json")
Invoke-ComposeChecked -ComposeArgs @("cp", "api:/tmp/storage-smoke.json", "$evidence/storage-smoke.json")

$failures = @()
& docker compose exec -T api python tools/deployment_check.py --output /tmp/deployment-evidence.json
if ($LASTEXITCODE -ne 0) { $failures += "HTTP deployment check" }
& docker compose cp api:/tmp/deployment-evidence.json "$evidence/deployment-evidence.json"
if ($LASTEXITCODE -ne 0) { $failures += "HTTP evidence file copy" }

& docker compose exec -T api python benchmark.py --policy --require-postgres --repeats 7 --output /tmp/postgres-ablation.json
if ($LASTEXITCODE -ne 0) { $failures += "PostgreSQL benchmark" }
& docker compose cp api:/tmp/postgres-ablation.json "$evidence/postgres-ablation.json"
if ($LASTEXITCODE -ne 0) { $failures += "PostgreSQL evidence file copy" }

if ($failures.Count) {
    throw "Checks did not all pass: $($failures -join ', '). Evidence collected so far is in reports/live-evidence."
}
Write-Host "Evidence collected: upload the three JSON files under reports/live-evidence, or zip that folder only."
Write-Host "After copying the evidence, stop this stack with: docker compose -p $env:COMPOSE_PROJECT_NAME down"
