# Windows MT5 实盘测试说明

`live_mt5_windows/` 保存 Windows Server 上运行 MT5 + DeepSeek 实盘测试的源码和启动脚本。

## 1. 文件说明

```text
mt5_live_runner.py             实盘/影子模式主程序
mt5_live_healthcheck.py        环境检查，不下单
send_mt5_discord_report.py     中文 Discord 状态报告
install_server_tasks.ps1       创建 Windows 计划任务
start_live_shadow.bat          影子模式启动
start_live_execute.bat         真实执行模式启动
run_healthcheck.bat            手动健康检查
send_report_once.bat           手动发送一次 Discord 报告
.env.example                   环境变量模板
```

## 2. 环境要求

- Windows Server 2019 或更新版本
- MetaTrader 5
- Python 打包产物或源码运行环境
- DeepSeek API key
- MT5 demo/live account
- Discord webhook

## 3. 配置

创建：

```text
live_runtime\.env
```

示例：

```text
DEEPSEEK_API_KEY=填写你的 DeepSeek API Key
DEEPSEEK_MODEL=deepseek-v4-pro
MT5_LOGIN=填写 MT5 login
MT5_PASSWORD=填写 MT5 password
MT5_SERVER=填写 MT5 server
MT5_TERMINAL_PATH=C:\Program Files\MetaTrader 5\terminal64.exe
DISCORD_WEBHOOK_URL=填写 Discord webhook
```

不要把 `live_runtime\.env` 提交到 GitHub。

## 4. 健康检查

运行：

```powershell
.\run_healthcheck.bat
```

检查项：

- `.env` 是否存在
- 必要环境变量是否设置
- MT5 terminal 路径是否可用
- MT5 是否能初始化
- 账户登录是否成功
- Discord webhook 是否可发送

## 5. 影子模式

影子模式不会下单，只记录模型决策：

```powershell
.\start_live_shadow.bat
```

建议先至少运行一个完整 K 线周期，确认：

- MT5 数据时间与程序判断一致
- prompt 和模型返回正常
- Discord 报告正常
- 没有重复处理同一根 K 线

## 6. 真实执行模式

真实下单：

```powershell
.\start_live_execute.bat
```

或者安装计划任务：

```powershell
.\install_server_tasks.ps1 -ExecuteTrading
Start-ScheduledTask -TaskName "AgentTrading-LiveRunner"
```

重要：不要让本地电脑和服务器同时运行真实执行模式，否则可能重复下单。

## 7. 计划任务

安装：

```powershell
.\install_server_tasks.ps1
```

默认创建：

- `AgentTrading-LiveRunner`
- `AgentTrading-DiscordHourlyReport`

启动：

```powershell
Start-ScheduledTask -TaskName "AgentTrading-LiveRunner"
Start-ScheduledTask -TaskName "AgentTrading-DiscordHourlyReport"
```

查看：

```powershell
Get-ScheduledTask -TaskName "AgentTrading-LiveRunner","AgentTrading-DiscordHourlyReport"
```

停止：

```powershell
Stop-ScheduledTask -TaskName "AgentTrading-LiveRunner"
```

## 8. 策略输入

实盘程序以 MT5 K 线更新时间为准。

当前设计：

- 决策基准：1h
- 上下文：15m / 1h / 4h / 1d
- 模型：`deepseek-v4-pro`
- 默认 long-only
- 可读取多周期技术指标和结构化摘要
- 当前不联网检索新闻

## 9. 风控说明

实盘代码会根据账户 equity、目标仓位比例、symbol 合约规格和最小手数计算下单量。

已知风险：

- MT5 杠杆是账户层属性，程序必须用 notional exposure 控制实际风险。
- 最小手数可能导致小账户实际暴露超过目标比例。
- 点差和滑点可能高于研究回测假设。
- 市场休市、交易限制、symbol 名称差异都可能导致失败。

## 10. 日志

运行时日志默认写入：

```text
live_logs\
```

状态文件默认写入：

```text
live_runtime\mt5_live_state.json
```

这些文件不应提交。

## 11. 打包

如果需要重新打包 EXE，可使用 PyInstaller：

```powershell
pyinstaller mt5_live_runner.spec
pyinstaller mt5_live_healthcheck.spec
pyinstaller send_mt5_discord_report.spec
```

打包产物在：

```text
dist\
build\
```

这些产物默认不提交。

## 12. 上线前检查

真实执行前必须确认：

- 旧的本地实盘进程已关闭。
- 服务器只运行一个 `AgentTrading-LiveRunner`。
- MT5 已登录正确账户。
- 所有未预期仓位已手动处理。
- Discord 报告能正常发送。
- 先运行 shadow，再切 execute。
- 初期使用 demo 或极小仓位。
