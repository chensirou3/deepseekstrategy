param(
    [string]$TaskPrefix = "AgentTrading",
    [switch]$ExecuteTrading
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Runner = Join-Path $Root "mt5_live_runner.exe"
$Reporter = Join-Path $Root "send_mt5_discord_report.exe"

if (!(Test-Path -LiteralPath $Runner)) {
    throw "Missing mt5_live_runner.exe"
}
if (!(Test-Path -LiteralPath $Reporter)) {
    throw "Missing send_mt5_discord_report.exe"
}

New-Item -ItemType Directory -Force -Path (Join-Path $Root "live_runtime") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Root "live_logs") | Out-Null

$Symbols = "AUDUSD,BTCUSD,ETHUSD,EURUSD,GBPUSD,NZDUSD,USDCAD,USDCHF,USDJPY,XAGUSD,XAUUSD"
$ModeArgs = "--skip-seen --symbols $Symbols --interval-seconds 300"
if ($ExecuteTrading) {
    $ModeArgs = "--execute $ModeArgs"
}

$LiveAction = New-ScheduledTaskAction -Execute $Runner -Argument $ModeArgs -WorkingDirectory $Root
$LiveTrigger = New-ScheduledTaskTrigger -AtLogOn
$LiveSettings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit ([TimeSpan]::Zero)

Register-ScheduledTask `
    -TaskName "$TaskPrefix-LiveRunner" `
    -Action $LiveAction `
    -Trigger $LiveTrigger `
    -Settings $LiveSettings `
    -Description "MT5 live runner. With ExecuteTrading=true it sends real orders." `
    -Force | Out-Null

$ReportAction = New-ScheduledTaskAction -Execute $Reporter -WorkingDirectory $Root
$ReportTrigger = New-ScheduledTaskTrigger `
    -Once `
    -At ((Get-Date).AddMinutes(5)) `
    -RepetitionInterval (New-TimeSpan -Hours 1) `
    -RepetitionDuration (New-TimeSpan -Days 3650)
$ReportSettings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 5)

Register-ScheduledTask `
    -TaskName "$TaskPrefix-DiscordHourlyReport" `
    -Action $ReportAction `
    -Trigger $ReportTrigger `
    -Settings $ReportSettings `
    -Description "Send MT5 live status to Discord every hour." `
    -Force | Out-Null

Write-Host "Created scheduled tasks:"
Get-ScheduledTask -TaskName "$TaskPrefix-LiveRunner","$TaskPrefix-DiscordHourlyReport" |
    Select-Object TaskName, State |
    Format-Table -AutoSize

Write-Host ""
Write-Host "Notes:"
Write-Host "1. Without -ExecuteTrading, LiveRunner is shadow mode."
Write-Host "2. For real trading, run: .\install_server_tasks.ps1 -ExecuteTrading"
Write-Host "3. Start live runner: Start-ScheduledTask -TaskName '$TaskPrefix-LiveRunner'"
Write-Host "4. Send report once: Start-ScheduledTask -TaskName '$TaskPrefix-DiscordHourlyReport'"
