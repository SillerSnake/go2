# Задаёт сетевому адаптеру постоянный IP для связи с роботом Unitree Go2.
# Запуск (PowerShell ОТ ИМЕНИ АДМИНИСТРАТОРА):
#     powershell -ExecutionPolicy Bypass -File tools\set_static_ip.ps1
# Скрипт покажет список адаптеров, спросит какой из них смотрит в робота и спросит подтверждение.
# Вернуть автоматические настройки: в ncpa.cpl -> Свойства адаптера -> IPv4 -> «Получить IP-адрес автоматически».

$ip = "192.168.123.222"
$mask = "255.255.255.0"

if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Host "Запустите PowerShell от имени администратора (правый клик -> Запуск от имени администратора)." -ForegroundColor Red
    exit 1
}

Write-Host "`nСетевые адаптеры:" -ForegroundColor Cyan
Get-NetAdapter | Where-Object { $_.Status -ne "Not Present" } | Format-Table Name, InterfaceDescription, Status -AutoSize

$name = Read-Host "Введите имя адаптера, к которому подключён кабель робота (колонка Name)"
$adapter = Get-NetAdapter -Name $name -ErrorAction SilentlyContinue
if (-not $adapter) { Write-Host "Адаптер '$name' не найден." -ForegroundColor Red; exit 1 }

Write-Host "`nАдаптеру '$name' будет задан IP $ip, маска $mask, без шлюза."
Write-Host "Его прежние настройки IP будут заменены."
$answer = Read-Host "Продолжить? (да/нет)"
if ($answer -notin @("да", "yes", "y", "д")) { Write-Host "Отменено."; exit 0 }

netsh interface ip set address name="$name" static $ip $mask
Write-Host "`nГотово. Проверка: ping 192.168.123.161" -ForegroundColor Green
