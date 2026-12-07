$env:PYTHONPATH = "src"
for ($i = 1; $i -le 5; $i++) {
    $out = & .\.venv\Scripts\python.exe -m pytest -q 2>&1
    $last = ($out | Select-Object -Last 1)
    Write-Host "Run ${i}: $last"
}
