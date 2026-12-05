$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path "models\transaction_rf_model.joblib")) {
    Write-Host "Training Transaction Fraud ML models (SMOTE + Random Forest + Isolation Forest)..." -ForegroundColor Cyan
    python -m ml.train_transaction_model
}
if (-not (Test-Path "models\qr_scam_model.joblib")) {
    Write-Host "Training Fake QR Scam ML classifier..." -ForegroundColor Cyan
    python -m ml.train_qr_model
}
if (-not (Test-Path "sample_qrs\legit_dmart_verified.png")) {
    Write-Host "Generating sample QR PNG images..." -ForegroundColor Cyan
    python -m qr_engine.generator
}

Write-Host "Starting Flask Backend API on http://127.0.0.1:5000 ..." -ForegroundColor Green
$flaskProc = Start-Process -FilePath "python" -ArgumentList "-m", "backend.app" -PassThru -NoNewWindow

Start-Sleep -Seconds 3
Write-Host "Starting Streamlit Dashboard on http://127.0.0.1:8501 ..." -ForegroundColor Green
try {
    python -m streamlit run frontend/streamlit_app.py --server.port 8501 --server.headless true
} finally {
    if ($flaskProc -and -not $flaskProc.HasExited) {
        Stop-Process -Id $flaskProc.Id -Force
    }
}
