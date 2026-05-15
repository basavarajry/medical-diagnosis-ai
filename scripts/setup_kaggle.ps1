# One-time Kaggle API setup (required for Brain MRI + COVID datasets)
# 1. Open https://www.kaggle.com/settings -> "Create New Token"
# 2. Save kaggle.json to %USERPROFILE%\.kaggle\kaggle.json

$kaggleDir = "$env:USERPROFILE\.kaggle"
$dest = "$kaggleDir\kaggle.json"

if (-not (Test-Path $kaggleDir)) {
    New-Item -ItemType Directory -Path $kaggleDir -Force | Out-Null
}

if (Test-Path $dest) {
    Write-Host "Kaggle config already exists: $dest"
} else {
    Write-Host "Download kaggle.json from https://www.kaggle.com/settings"
    Write-Host "Then save it to: $dest"
    Write-Host ""
    Write-Host "Or paste username and key:"
    $user = Read-Host "Kaggle username"
    $key = Read-Host "Kaggle API key"
    @"
{"username":"$user","key":"$key"}
"@ | Set-Content -Path $dest -Encoding UTF8
    Write-Host "Saved $dest"
}

Write-Host "Testing Kaggle CLI..."
kaggle datasets list -s "brain tumor mri" | Select-Object -First 3
Write-Host ""
Write-Host "Then run: python scripts/download_datasets.py --only kaggle_mri,kaggle_covid"
