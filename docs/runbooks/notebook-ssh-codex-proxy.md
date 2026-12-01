# Notebook SSH、反向代理、Codex 与 Antigravity 恢复操作手册（Windows → Linux）

> 更新：2026-12-01。适用于 LRCP 实验 Notebook 被释放、重建或更换 Windows 工作主机后的远程开发恢复。2026-11-30 已验证 SSH、OpenAI 代理和 Codex；2026-12-01 补充 Antigravity 远程代理修复案例（第 8.2 节）。两次均由用户确认工具正常使用。实际环境变化时以现场测试为准。

## 1. 目标与配置原理

Notebook 可以通过 SSH 接受 Windows 端发起的连接，但不一定可以直接访问外部服务。Windows 已运行 SakuraCat 或其他支持 HTTP CONNECT 的本地代理时，可以使用 SSH RemoteForward 把 Notebook 本地回环端口转发到 Windows 本地代理。

```text
Windows VS Code / OpenSSH ──SSH:22──> Linux Notebook

Notebook Codex / Antigravity / curl
  → Notebook 127.0.0.1:19080
  → SSH 反向转发（RemoteForward）
  → Windows 127.0.0.1:12450（SakuraCat HTTP/Mixed 端口）
  → HTTPS 目标服务
```

不需要在 Notebook 上另外搭建代理服务器，也不需要持续运行额外的 PowerShell 隧道窗口，只要实际承担转发的 SSH 会话仍在线且 Windows 代理正常。正常使用须符合所在网络及服务的使用规定。

| 参数 | 推荐模板 / 既有经验 | 是否需要重新核实 |
| --- | --- | --- |
| Notebook 地址 | `NEW_NOTEBOOK_IP`（占位符） | 每次重建必查 |
| SSH 别名 | `lrcp-notebook` | 可复用；多实例请使用不同别名 |
| SSH 用户 | `root`（本次实测） | 以平台给出的登录用户为准 |
| SSH 端口 | `22` | 以平台给出的端口为准 |
| Windows 私钥 | `~/.ssh/id_rsa` | 同一主机、同一授权可复用 |
| Windows HTTP/Mixed 代理 | `127.0.0.1:12450` | 每台主机现场确认；另一台曾使用 12451 |
| Notebook 反向代理 | `127.0.0.1:19080` | 检查是否被占用 |
| Codex 配置 | `~/.codex/.env` | 新 Notebook 需检查或重建 |
| Antigravity 代理配置 | VS Code Remote Settings JSON（第 8.2 节） | 更换实例或主机后检查 |

本仓库公开，因此不记录实际内网地址、个人目录名、密钥内容、认证 Cookie、OAuth Token 或真实连接日志。以下命令中的地址占位符必须替换；端口如有变化应同步修改。

## 2. Windows：先验证 SSH 网络与公钥

在本地 Windows PowerShell 5.1 中执行（不是 Notebook 网页终端）：

```powershell
$NotebookIP = 'NEW_NOTEBOOK_IP' # 改为实际地址
Test-NetConnection $NotebookIP -Port 22
Test-Path "$env:USERPROFILE\.ssh\id_rsa"
```

预期 `TcpTestSucceeded : True`；私钥文件存在时 `Test-Path` 返回 `True`。如果平台提供非 22 端口，请替换。网络不通时先检查 Notebook 是否启动、地址/端口是否正确及本地网络路由，不要先改密钥或代理。

打开 SSH 配置：VS Code 按 Ctrl+Shift+P，选择 `Remote-SSH: Open SSH Configuration File`，或在 PowerShell 执行：

```powershell
notepad "$env:USERPROFILE\.ssh\config"
```

先只调整对应 Host 块，保留其他机器配置。第一次诊断可先不加 RemoteForward：

```sshconfig
Host lrcp-notebook
    HostName NEW_NOTEBOOK_IP
    User root
    Port 22
    IdentityFile ~/.ssh/id_rsa
    IdentitiesOnly yes
    PreferredAuthentications publickey
    ServerAliveInterval 30
    ServerAliveCountMax 3
```

使用真实的远程账号；`root` 是本次成功使用的账号，并非所有 Notebook 的固定账号。Windows 本地用户名不代表 Linux 登录用户。

```powershell
ssh -G lrcp-notebook | Select-String '^(hostname|user|port|identityfile|remoteforward) '
ssh -v -o ClearAllForwardings=yes lrcp-notebook
```

`ClearAllForwardings=yes` 仅用于本次诊断，排除代理端口争抢。成功标志为 `Server accepts key`、`Authenticated ... using "publickey"` 和远程 shell 提示符。进入后执行 `whoami`、`hostname`、`echo "$HOME"` 确认身份，再执行 `exit` 返回 Windows。

### 2.1 公钥认证失败时

本次实际故障：TCP 和 SSH 握手正常，本地 RSA 公钥已提交，但使用 Windows 用户名作为 Linux 用户时被拒绝；改用平台的 root 用户后原密钥立即被接受。

若平台确认为 root，可在不改 config 的情况下测试：

```powershell
ssh -v -o ClearAllForwardings=yes -l root lrcp-notebook
```

若仍失败，查看 Windows 公钥指纹，必要时从原私钥导出公钥（不会重新生成私钥）：

```powershell
ssh-keygen -lf "$env:USERPROFILE\.ssh\id_rsa.pub"
# 若 .pub 不存在或需要确认私钥实际对应的公钥：
ssh-keygen -y -f "$env:USERPROFILE\.ssh\id_rsa"
```

通过有权限的 Notebook 网页终端确认账号及公钥配置：

```bash
whoami
echo "$HOME"
ls -ld ~/.ssh
ls -l ~/.ssh/authorized_keys
ssh-keygen -lf ~/.ssh/authorized_keys
```

仅当确认账号正确、授权公钥确实缺失、且平台允许自行管理时，在目标账号的网页终端添加公钥：

```bash
mkdir -p ~/.ssh
chmod 700 ~/.ssh
nano ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

在文件中新起一行粘贴 Windows 完整公钥，保留原有条目。确认文件归目标用户所有；不复制私钥、不开启密码登录、不放宽 sshd 权限。若平台集中管理密钥，优先通过平台设置恢复。

若出现 `REMOTE HOST IDENTIFICATION HAS CHANGED`，先通过可信的 Notebook 平台或管理员核实新服务器指纹。例如在有权限的网页终端查看 `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`（实际算法和路径以服务端配置为准）。仅在确认合法重建且指纹匹配后，备份 known_hosts，再用 `ssh-keygen -R <实际地址>` 删除该地址的旧记录；非默认端口使用 `[地址]:端口`。不要关闭 StrictHostKeyChecking，不要清空整个 known_hosts。

## 3. Windows：验证本地 HTTP 代理

启动 SakuraCat，在其设置中确认 HTTP 或 Mixed 监听端口；不要把纯 SOCKS 端口当作 HTTP 端口。以下使用 12450：

```powershell
$ProxyPort = 12450
Get-NetTCPConnection -LocalPort $ProxyPort -State Listen | Select-Object LocalAddress,LocalPort,OwningProcess
curl.exe -sS -o NUL --connect-timeout 10 --max-time 30 -x "http://127.0.0.1:$ProxyPort" -w "HTTP=%{http_code} CONNECT=%{http_connect} TLS=%{time_appconnect}s`n" https://auth.openai.com/
Write-Host "EXIT_CODE=$LASTEXITCODE"
```

实测成功类型：`HTTP=200 CONNECT=200 TLS=...`，`EXIT_CODE=0`。HTTP 302 也可能正常。若本地测试超时，先排查本地代理是否运行、端口类型、节点和规则；此时无需修改 Notebook。PowerShell 5.1 的 `curl` 是 Invoke-WebRequest 别名，因此须使用 `curl.exe`。

## 4. Windows：启用自动 SSH RemoteForward

在第 2 步 SSH 登录和第 3 步本地代理都成功后，将对应 Host 块调整为以下最终模板：

```sshconfig
Host lrcp-notebook
    HostName NEW_NOTEBOOK_IP
    User root
    Port 22
    IdentityFile ~/.ssh/id_rsa
    IdentitiesOnly yes
    PreferredAuthentications publickey
    ServerAliveInterval 30
    ServerAliveCountMax 3
    RemoteForward 127.0.0.1:19080 127.0.0.1:12450
```

RemoteForward 左侧为 Notebook 的监听地址与端口，右侧为 Windows 本地代理。两侧都绑定回环地址，避免将代理暴露到整个网络。若本地实际端口为 12451，则只修改右侧；如果远程端口改了，也必须同步修改 Notebook 的所有代理变量。

不要默认添加 `ExitOnForwardFailure yes`：VS Code 可能建立多个 SSH 会话，而固定的 19080 端口可能由其中一个会话占用，额外会话可能因此退出。也不要默认添加固定的 `LocalForward ...:1455`，避免与 Codex 登录回调或其他会话抢占端口。发生冲突时要检查真正承担转发的会话，而非仅忽略报错。

退出旧的 SSH 会话（确认不会影响正在运行的任务），在 VS Code 按 Ctrl+Shift+P，选择 `Remote-SSH: Connect to Host...` → `lrcp-notebook`。如提示远程平台，选择 Linux。等待远程窗口连接完成，再打开其集成终端。左下角应显示 SSH 远程主机，终端提示符应类似 `root@nb-...:~#`。

如 VS Code Server 安装因网络失败，可先检查 Remote-SSH 输出日志；必要时使用 Remote-SSH 的 Local Server Download 设置（本地下载并传输），而不是反复重装 SSH。

## 5. Notebook：验证反向代理

以下均在 Linux Notebook 的 SSH 终端执行，不是在 `PS C:\...>` 下执行。

```bash
ss -lntp | grep ':19080'
curl -sS -o /dev/null --connect-timeout 10 --max-time 30 -x http://127.0.0.1:19080 -w 'HTTP=%{http_code} CONNECT=%{http_connect} TLS=%{time_appconnect}s\n' https://auth.openai.com/
echo "EXIT_CODE=$?"
```

预期监听：`127.0.0.1:19080`，进程通常为 `sshd` 或 `sshd-session`。实测 `HTTP=200 CONNECT=200`，TLS 握手成功。监听存在仅说明端口被绑定，curl 成功才证明代理链路实际可用。

若无监听，检查有效 SSH config、重新连接、检查 SSH 转发错误和服务端转发权限；若监听存在但 curl 失败，复查 Windows 本地代理及拥有监听的 SSH 会话。不要随意 kill 所有 sshd 进程。若远程端口被无关任务占用，可选择另一个空闲回环端口，修改全部对应配置后重连。

### 5.1 临时手动隧道（仅用于故障隔离）

如果 VS Code 自动转发未能验证，可在 Windows 新 PowerShell 窗口使用同一份带 RemoteForward 的 config 建立独立隧道（先确认远程端口没有被其他会话占用）：

```powershell
ssh -v -N -o ExitOnForwardFailure=yes lrcp-notebook
```

此命令正常情况下会持续运行且不进入 shell。通过另一个 SSH 连接或 Notebook 终端执行第 5 步 curl。完成诊断后 Ctrl+C 停止临时隧道，恢复自动转发。若只是为了建立普通诊断 shell，继续使用 ClearAllForwardings=yes。不要同时为同一端口建立多个独立隧道。

## 6. Notebook：配置 Codex 代理变量

新建 Notebook 通常不会自动继承旧实例的用户目录配置。使用当前远程用户的 HOME（本次为 /root）。

```bash
mkdir -p ~/.codex
nano ~/.codex/.env
```

若文件已存在，只修改对应代理行，保留其他合法配置；不要上传真实 .env。写入以下内容：

```dotenv
HTTP_PROXY=http://127.0.0.1:19080
HTTPS_PROXY=http://127.0.0.1:19080
http_proxy=http://127.0.0.1:19080
https_proxy=http://127.0.0.1:19080
NO_PROXY=localhost,127.0.0.1,::1
no_proxy=localhost,127.0.0.1,::1
```

使用 nano 时 Ctrl+O、Enter 保存，Ctrl+X 退出。HTTPS_PROXY 的值仍为 http://，因为这里是 HTTP CONNECT 代理，而非 TLS 加密的代理入口。大小写变量用于不同客户端兼容；NO_PROXY 避免本地回环请求走外部代理。其他项目如需直连内网服务，应按实际需求保留或补充 NO_PROXY。

```bash
chmod 600 ~/.codex/.env
ls -l ~/.codex/.env
```

预期权限 `-rw-------`。确认文件为自己创建、内容可信且符合 shell 语法后，再加载到当前终端（source 会执行文件内容，不要加载陌生文件）：

```bash
set -a
source ~/.codex/.env
set +a
env | grep -iE '^(http_proxy|https_proxy|all_proxy|no_proxy)='
```

以上变量应指向 Notebook 本地 19080（或实际使用的端口）。如存在其他代理变量，先明确用途，避免无条件覆盖其他项目。输出代理变量之前注意其中是否含代理用户名、密码。

## 7. Notebook：验证自动代理

不加 `-x`，检查环境变量或客户端配置是否使 curl 自动使用 HTTP 代理。

```bash
for url in https://auth.openai.com/ https://chatgpt.com/ https://api.openai.com/v1/models; do
  printf '%s ' "$url"
  curl -sS -o /dev/null --connect-timeout 10 --max-time 30 -w 'HTTP=%{http_code} CONNECT=%{http_connect} TLS=%{time_appconnect}s\n' "$url"
  printf 'EXIT_CODE=%s\n' "$?"
done
```

| 服务 | 判断依据 |
| --- | --- |
| auth.openai.com | HTTP 200 或 302，CONNECT 200 |
| chatgpt.com | HTTP 200 或其他可解释的 HTTP 响应，CONNECT 200 |
| api.openai.com/v1/models | 未提供 API 凭据时 HTTP 401 通常正常，CONNECT 200 |

本次实际观察到 auth HTTP 302、chatgpt HTTP 200，均 CONNECT 200。API 测试是补充诊断，未记录本次实际返回值。403/429 等状态仅证明收到响应，不代表服务授权、区域或业务请求正常。若 CONNECT 为 000，需要区分直连成功还是代理连接失败。

需要进一步确认代理来源时，可检查 curl 的详细日志中的 `Uses proxy env variable` 与 `Trying 127.0.0.1:19080`，但不要上传完整 verbose 日志；其中可能有 Cookie、认证头。`curl` 测试只证明网络，不能替代 Codex 登录与模型请求测试。

## 8. VS Code：安装、启动及验证 Codex

1. 在连接 Notebook 的 VS Code 远程窗口打开 Extensions，查找官方 OpenAI Codex 扩展；按界面提示在适用的扩展宿主（本地或 SSH 远程）安装/启用。已安装则无需重新安装。
2. Ctrl+Shift+P → `Developer: Reload Window`。重新打开 Codex 面板，按正常登录流程完成认证。
3. 发送一条简单消息，例如“只回复 OK，不修改任何文件”，确认能够完成一次真实对话。

本次实测结论：SSH、代理网络、.env 配置完成后，用户确认 Codex 已下载并正常使用。未单独采集扩展宿主的环境变量，因此不能断言仅靠 .env 在所有版本中都能自动生效。

若 CLI 已安装，可在同一已加载代理变量的远程终端执行 `command -v codex`、`codex --version`，然后按其交互登录流程测试。CLI 成功不能自动证明 VS Code 扩展也使用了代理。

### 8.1 curl 已通过但 Codex 登录或对话失败

- 先检查 Codex/Remote-SSH 输出日志中的具体报错，区分 OAuth token exchange、HTTP 403/429、超时、流式连接失败和本地回调端口冲突。
- `source ~/.codex/.env` 只会影响当前 shell 与其子进程；已运行的 VS Code Server 或扩展宿主不一定继承。确认 Codex 安装位置、版本、实际运行账号和环境变量，再决定是否需要该版本支持的持久化远程扩展宿主配置。不要凭猜测反复改全局系统代理。
- 远程 Linux 可用 `ps -eo pid,comm | grep -Ei 'codex|node'` 定位相关进程。确认 PID 后，可由有权限的用户在本机用 `tr '\0' '\n' < /proc/<PID>/environ | grep -iE '^(http_proxy|https_proxy|all_proxy|no_proxy)='` 检查进程启动环境（将 `<PID>` 替换为数字）。只在本机查看并脱敏，不要输出整个 environ；该检查也不能证明应用内部最终选择的网络配置。
- 若是本地扩展宿主，确认 Windows 的代理设置及实际进程环境；若为远程宿主，则确保远程代理可用且按对应版本的官方方式传递环境。不要通过关闭 TLS 校验或复制认证文件绕过登录。
- 如果重载窗口无效，先保存工作并确认无重要远程任务受影响，再按需要断开并重新连接远程窗口；进一步重启 VS Code Server 前应评估是否影响其他连接和训练任务。

### 8.2 Antigravity：远程扩展继承本地代理导致启动失败（2026-12-01 实测已解决）

适用场景：Windows 主机通过 VS Code Remote-SSH 连接算力平台的 Linux Notebook，Antigravity 安装于远端。已有第 4–5 节的 SSH 反向代理；Codex 与 Antigravity 可以共用这条链路。

**实际故障**：Antigravity 面板显示 `Couldn't load this view`，获取 Linux AMD64 CLI 更新清单失败，错误为 `fetch failed; cause: connect ECONNREFUSED 127.0.0.1:12450`。

远程进程的 127.0.0.1 指向 Notebook 自己。12450 在此前配置中是 Windows 代理端口；Notebook 的代理入口是 19080。故障表现与远程扩展错误使用本地代理配置一致。没有单独读取故障进程环境，因此不把代理配置来源视为已独立证实。`~/.codex/.env` 是 Codex 的专用配置，不保证 Antigravity 会读取。

**步骤 A：先诊断，不修改已正常运行的 SSH 或 Codex。** 以下三条命令在 VS Code 的远程 Linux 终端中执行：

```bash
ss -lntp | grep -E ':(12450|12451|19080)\b'
env | grep -iE '^(http_proxy|https_proxy|all_proxy|no_proxy)='
curl -sS -o /dev/null --connect-timeout 10 --max-time 30 -x http://127.0.0.1:19080 -w 'HTTP=%{http_code} CONNECT=%{http_connect}\n' https://antigravity-cli-auto-updater-974169037036.us-central1.run.app/manifests/linux_amd64.json
```

第三条命令使用当次报错中的公开更新清单 URL。若以后版本更换服务地址或平台架构，以当前实际报错中的 HTTPS URL 为准；不要盲目使用旧地址。不要将含认证信息的 URL 或环境变量输出上传到公开仓库。

| 检查项 | 2026-12-01 实际结果 | 判断 |
| --- | --- | --- |
| Notebook 19080 | 127.0.0.1:19080 LISTEN，sshd-session | 转发入口存在 |
| Notebook 12450 / 12451 | 未监听 | Windows 端口无需在 Notebook 重复监听 |
| 当前 shell 代理变量 | 无输出 | 当前 shell 未加载代理变量；不代表扩展宿主环境为空 |
| Antigravity 更新清单 | HTTP=200 CONNECT=200 | 现有 19080 转发可以访问目标服务 |

若 19080 不监听或目标请求失败，先返回第 3–5 节排查 Windows 代理端口、SSH 会话及目标服务连通性。若 HTTP=200 CONNECT=200，但扩展仍尝试连接 12450，则优先进行步骤 B。

**步骤 B：修改 VS Code 的远程设置。**

1. 在已经连接 Notebook 的远程 VS Code 窗口按 Ctrl+Shift+P。
2. 搜索并选择 `Preferences: Open Remote Settings (JSON)`。必须是 Remote Settings，避免把 Notebook 的 19080 写进 Windows 本地 User Settings 或共享 Workspace Settings。
3. 将下列四项合并到原有 JSON/JSONC 对象中。若字段已存在，修改原字段值；保留其他设置，避免重复键。

```json
{
    "http.useLocalProxyConfiguration": false,
    "http.proxy": "http://127.0.0.1:19080",
    "http.proxySupport": "override",
    "http.proxyStrictSSL": true
}
```

| 设置 | 用途 |
| --- | --- |
| http.useLocalProxyConfiguration | 禁止远端继承 Windows 本地代理配置 |
| http.proxy | 指定 Notebook 回环代理入口；这里不是 Windows 的 12450/12451 |
| http.proxySupport | 使用 VS Code 扩展代理支持的 override 模式 |
| http.proxyStrictSSL | 保持 TLS 证书校验 |

如远程端口已更换，应同步修改 http.proxy。不要关闭 TLS 校验；不要为了适配扩展而额外开放远程代理到 0.0.0.0。不同 VS Code 或扩展版本的代理实现可能不同。

**步骤 C：保存并验收。** 按 Ctrl+Shift+P，执行 `Developer: Reload Window`，重新打开 Antigravity，若仍显示旧错误则点击 `Try again`。检查面板是否成功加载、必要时按正常认证流程登录，并进行一次实际使用测试。

实测结果：按照上述远程设置修复路径，用户于 2026-12-01 确认 Antigravity 可以正常使用。未单独采集修复后的扩展宿主进程环境、扩展版本及逐项运行日志，故不声称已独立验证每个字段的作用或所有版本均适用。

**步骤 D：仅在仍失败时继续定位。**

- 若仍然 ECONNREFUSED 12450，检查远程设置是否生效、有无其他代理设置覆盖以及扩展实际运行位置。可以结合第 8.1 节的进程环境检查方法，仅查看相关代理变量并脱敏；不要直接导出全部环境。
- 若连接目标已改为 19080 但仍然失败，复测步骤 A；按具体 HTTP 状态、TLS 或认证错误定位，避免把所有故障归结为端口错误。
- 暂不修改 /etc/environment、.bashrc 或全局 Windows 代理，也不直接杀掉所有 sshd、VS Code Server 进程。重启远程服务前先确认是否会影响训练及其他会话。

**与 Codex 共存的最终结构**

```text
Codex         → ~/.codex/.env（按需）             ┐
Antigravity   → VS Code Remote Settings           ├→ Notebook 127.0.0.1:19080
                                                  ┘        ↓ SSH RemoteForward
                                                    Windows 本地 HTTP/Mixed 代理
                                                           ↓
                                                    各工具所需 HTTPS 服务
```

两个工具共享同一条经过验证的 SSH 反向转发，无需各自新增代理服务器或隧道。终端 curl 自动代理是否生效和远程扩展是否正常运行应分别验收。

## 9. 故障定位速查表

| 现象 | 最可能的故障层 | 下一步 |
| --- | --- | --- |
| TCP 22 不通 | 网络/Notebook 未就绪 | Test-NetConnection，核实地址和端口 |
| Permission denied (publickey) | 用户名、公钥或远程权限 | 核实平台用户；本次 root 成功、Windows 用户名失败 |
| known_hosts2 / id_rsa-cert / ssh-agent 不存在 | 普通调试提示 | 普通私钥认证成功时不需修复这些文件 |
| 主机指纹变化 | 实例重建或身份异常 | 可信渠道核对新指纹后仅更新对应记录 |
| SSH 正常但 VS Code 失败 | 远程扩展/Server 安装或 shell 初始化 | 查看 Remote-SSH 日志，隔离转发后测试 |
| Windows curl 12450 超时 | SakuraCat 本地代理 | 检查实际 HTTP/Mixed 端口、监听、节点 |
| remote port forwarding failed | 19080 冲突或转发权限 | 检查当前监听与负责会话；不默认强制退出所有 SSH |
| Notebook 19080 有监听但 curl 失败 | 转发/本地代理 | 先复测 Windows，再复测远程明确代理 |
| ss 无法识别 / curl -sS 参数报错 | 在 Windows 执行了 Linux 命令 | 切换到远程终端；Windows 使用 curl.exe |
| curl -x 成功而不加 -x 失败 | 环境变量未加载或被覆盖 | 检查 .env、source、env |
| curl 成功但 Codex 不工作 | 扩展宿主环境、认证或业务连接 | 第 8.1 节，按具体日志定位 |
| Antigravity Couldn't load this view / ECONNREFUSED 127.0.0.1:12450 | 远程端使用了 Windows 代理端口 | 第 8.2 节：显式 curl 验证 19080，再设置 Remote Settings |
| Antigravity 更新清单 HTTP 200 但面板失败 | 扩展代理配置、认证或其他启动环节 | 按错误定位，检查 Remote Settings 和实际扩展宿主 |

## 10. 每次重建后的验收清单

- [ ] 新 Notebook IP、用户、端口已核实。
- [ ] 本地 SSH 密钥存在且已通过公钥认证。
- [ ] Windows HTTP/Mixed 代理端口明确，本地 curl CONNECT 200。
- [ ] RemoteForward 使用实际端口，两端回环绑定。
- [ ] VS Code 成功进入 Notebook 远程窗口。
- [ ] Notebook 19080 监听及显式代理 curl 成功。
- [ ] ~/.codex/.env 正确保存、权限 600。
- [ ] 当前 shell 自动代理测试通过。
- [ ] Codex 实际登录并完成一次对话（如需使用）。
- [ ] Antigravity 更新清单显式代理测试成功，Remote Settings 指向 19080，并确认面板和实际使用正常（如需使用）。
- [ ] 未公开私钥、Token、Cookie 或真实内网地址。

实例被删除后，旧 IP、用户目录、远程扩展与代理文件可能丢失。保留在 Windows 的 SSH config 可以复用，但必须更新新地址并重新验证。Windows 代理停止或负责 RemoteForward 的 SSH 会话断开时，Notebook 的代理链路也会失效。

## 11. 供网页端 ChatGPT 直接复用的提示词

每次创建新 Notebook 后，把本文件链接和下面的提示词发给 ChatGPT 网页端（连接 GitHub 插件时也可直接要求读取仓库文件）。

```text
请先读取 GitHub 仓库 Judecoodingspace/LRCP 的
docs/runbooks/notebook-ssh-codex-proxy.md，按照已验证的流程
逐步协助我恢复 VS Code Remote-SSH、SakuraCat 反向代理及 Codex / Antigravity。

本次 Notebook IP：<填实际 IP>
SSH 用户：<平台给出的用户；不清楚就核实>
SSH 端口：<实际端口，通常为 22>
Windows HTTP/Mixed 代理端口：<实际端口，如 12450>
本地私钥路径：<实际路径或 ~/.ssh/id_rsa>
需要恢复的工具：<Codex / Antigravity / 两者>
当前状态/报错：<填已执行命令与脱敏输出>

请一次只排查一个故障层，先验证再修改：
Windows TCP → SSH 公钥 → Windows 本地代理 → VS Code 连接
→ Notebook RemoteForward → 所需工具的代理配置及实际使用验证。
Codex 按第 6–8.1 节；Antigravity 按第 8.2 节。
Antigravity 若报 ECONNREFUSED 12450，先验证远端 19080，
成功后检查 Remote Settings，不另建代理或改全局环境。
每一步标明在 Windows PowerShell 还是 Notebook Linux 终端执行，
给出可直接复制的命令、成功标志和失败后的分支。
已经通过的环节不要重复修改；不要重新生成有效密钥，
不要关闭主机指纹或 TLS 校验，不要直接重置系统配置，
不要要求我上传 Token、Cookie、私钥或完整环境变量。
最终以所需工具的实际登录（如需）及正常使用作为恢复完成标准。
```

参考（官方文档入口；具体版本行为以实际安装环境为准）：

- VS Code Remote SSH: https://code.visualstudio.com/docs/remote/ssh
- VS Code Remote Troubleshooting: https://code.visualstudio.com/docs/remote/troubleshooting
- OpenSSH ssh_config: https://man.openbsd.org/ssh_config
- curl 手册: https://curl.se/docs/manpage.html
