# Train all baseline models with comprehensive evaluation
# This script trains SARIMA, ETS, and Random Forest for all 3 nodes

Write-Host "=== Training Baseline Models ===" -ForegroundColor Cyan
Write-Host "This will train 9 models (3 types x 3 nodes)"
Write-Host ""

$models = @("rf", "ets", "arima")
$nodes = @("node1_with_weather", "node2_with_weather", "node3_with_weather")

$total = $models.Count * $nodes.Count
$current = 0

foreach ($model in $models) {
    foreach ($node in $nodes) {
        $current++
        Write-Host "[$current/$total] Training $model on $node..." -ForegroundColor Yellow
        python -m timeseries_forecasting train --model $model --series $node --comprehensive-eval
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ERROR: Training failed for $model on $node" -ForegroundColor Red
        } else {
            Write-Host "Done: $model on $node" -ForegroundColor Green
        }
        Write-Host ""
    }
}

Write-Host "=== All baseline models trained ===" -ForegroundColor Cyan
