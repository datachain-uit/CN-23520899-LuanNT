# Chạy ứng dụng demo với nền sáng (giao diện A/B/C dựng trên nền sáng; bảng st.dataframe không đổi màu được bằng CSS).
# Dùng từ gốc kho:  powershell -ExecutionPolicy Bypass -File app/run_demo.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
foreach ($v in "KLTN_DATA_ROOT", "KLTN_RQ2_RESULTS") {
    if (-not [Environment]::GetEnvironmentVariable($v)) { Write-Host "Chưa đặt $v (xem README, mục Demo)." -ForegroundColor Yellow }
}
if (-not $env:KLTN_CEL_RESULTS) { Write-Host "Chưa đặt KLTN_CEL_RESULTS: trang 4 sẽ báo thiếu gói tính sẵn." -ForegroundColor Yellow }
if (-not $env:KLTN_CEL_REF) { Write-Host "Chưa đặt KLTN_CEL_REF: trang 4 chưa tải được tệp CEL (cần thư mục 139 tệp CEL tham chiếu, R và R_LIBS_USER nếu gói cài riêng)." -ForegroundColor Yellow }
python -m streamlit run app/app.py --theme.base light @args
