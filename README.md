# Qwen4-35B-A3B · 单卡 NVIDIA A10

一台 Linux x86_64 主机、一张空闲的 24 GB A10。用 Docker 运行 [W4A16 AutoRound 权重](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound/tree/0ac5aee7779a5e2b0577361c0d7037beb6a22cd5) 和 [vLLM 的 Qwen4 镜像](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)。默认使用分层缓存和入口代理，支持切换至显卡 KV 版。

## 首次启动

在目标机器的仓库根目录执行。当前账号需能调用本机 Docker、`hf download` 并写入数据盘。驱动和 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) 需已配置到 Docker。宿主机只用 Bash、常用 GNU 工具和 `flock`，Python、vLLM 和代理依赖均使用镜像里的版本。

```bash
./deploy.sh check
./deploy.sh up
./deploy.sh status
```

只执行 `./deploy.sh` 也会准备并启动默认版本。仓库默认在 `./data` 存模型和缓存。**如果仓库不在数据盘上，先设置下面的目录**，后续管理时沿用相同路径。不要把尚未挂载的数据盘目录当作普通文件夹使用。

```bash
export DATA_DIR=/srv/qwen4-a10
# 已经按博客下载过 0ac5aee 完整快照时，再设置这一项
# export MODEL_DIR=/srv/models/Qwen4-35B-A3B-W4A16-AutoRound-0ac5aee
```

实测环境为 Ubuntu 22.04.5、驱动 580.126.20、12 vCPU、约 42 GiB 主存、200 GiB SSD。容器限 38 GiB 内存，8 GiB 共享内存上限。模型快照约 42.32 GB，另给镜像、下载缓存和编译缓存留空间。Docker 根目录可能和数据盘分属不同分区。首次运行还需要能访问 Docker Hub 与 Hugging Face。

- `check` 查看 Docker 架构、磁盘和主机可见的 GPU。首次准备阶段先拉镜像验证容器内的 GPU 0，再开始下载权重。
- `up` 下载到同盘的 `.partial` 目录，中断后可重试。用[固定清单](scripts/model.sha256)校验 37 个文件后才移动到正式位置。完整的已有快照会就地只读校验。要求独立的普通文件目录，不能直接挂载含符号链接的 HF 缓存快照。固定镜像和完整模型都在本机时可离线使用。
- 准备程序在无网络的临时容器里校验模型、对固定源码应用补丁并做语法检查。推理阶段启用 `--trust-remote-code`，只读挂载模型和补丁。保留已部署容器依赖的模型目录及 `releases/` 子目录。
- 首次编译需要等待。启动时默认给健康检查 1,200 秒，再检查模型名、131,072 窗口和一道实际问答。若宿主机有 curl，还会检查宿主机映射端口。只在验收通过后设置重启策略。
- 同名手动容器会让脚本退出。请先确认原服务的用途，避免两个模型抢占同一张显卡。脚本不修改现有网关、系统驱动或 Docker 配置。

## 发一条请求

宿主机地址为 `http://127.0.0.1:8017/v1`，模型名为 `qwen4-35b-a3b`。服务没有内置鉴权。宿主机只发布回环端口，按需连接受信任的 Docker 网络。

```bash
curl -fsS http://127.0.0.1:8017/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"37 加 58 等于多少？只回复数字。"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":32,"temperature":0}'
```

## 两种模式

| 参数 | `tiered`（默认） | `gpu-kv` |
|---|---|---|
| 建议场景 | 多个 Agent 反复读长材料 | 短对话、偶尔读一份长文 |
| GPU KV 字节数 | 1,960,837,120 | 2,280,000,000 |
| 主存缓存 | 主 KV 10 GiB，索引及 31 组状态 2 GiB | 不另设 KV 主存池 |
| 前缀缓存 | 开启 | 关闭 |
| 请求入口 | 8000 代理转发至 127.0.0.1:8001 | 8000 直连 vLLM |
| 静图 | 含历史消息最多 4 张，共享 1,024 个视觉 token | 1 张，面积上限 768 × 768 |
| 验收后的重启策略 | `unless-stopped` | `no` |

两版使用同一固定快照、单步 MTP、FP8 KV 和 BF16 循环状态。输入词表与视觉塔合计约 1.78 GiB 放到主存，PLE 表从 SSD 按需读取。每条输入加输出最多 131,072 个 token，调度上限 8 条序列。显卡 KV 版可直接用 `DEPLOY_MODE=gpu-kv ./deploy.sh up` 首次部署。

分层缓存版的[补丁](patches/)负责分批搬运、显卡副本回收、索引与状态备份、异步恢复时的锁管理。[入口代理](proxy/admission.py)按请求长度、序列数和显卡块数共同放行。**要复测六路长文并行输出，使用流式请求并设 n=1**。等到首段有效输出才放下一条长请求。非流式长请求通常要等上一条完成。6 份全新材料同时到达时，最后一条曾等 243.59 秒，网关与客户端都需留足读超时。

## 管理和切换

```bash
./deploy.sh sources                  # 固定版本、镜像及存储路径
./deploy.sh prepare                  # 预下载、校验并试打补丁，不启停服务
./deploy.sh logs                     # 跟踪日志，Ctrl+C 退出
./deploy.sh status                   # 查看 GPU、入口等待和引擎队列
./deploy.sh stop
./deploy.sh start
```

`up` 复用已有同模式、同端口的托管容器。要应用改动或更换模式，用 `switch`。**切换会暂停服务并丢失内存前缀**。先从网关暂停新请求，通过 `status` 确认代理和引擎没有在途请求，再执行所需的一条命令。

```bash
./deploy.sh switch gpu-kv
# ./deploy.sh switch tiered
# ./deploy.sh rollback
```

`switch` 会重新校验文件并建立独立的运行目录。新容器创建后才停旧容器。若启动或基础验收失败，脚本尝试恢复原名称与运行状态，保留失败容器供查看日志。成功后也会保留旧容器，`rollback` 按记录的容器 ID 恢复上一版。断电或强制终止脚本时，先用 `docker ps -a` 查看实际状态。

按需在启动与切换前设置环境变量，脚本不会自动加载 .env。

| 环境变量 | 默认值及用法 |
|---|---|
| `DATA_DIR` | 仓库下的 data，使用绝对路径 |
| `MODEL_DIR` | 数据目录下 models 中带版本号的快照 |
| `CONTAINER_NAME` | qwen4-35b-a3b-w4a16 |
| `HOST_PORT` | 8017 |
| `DOCKER_NETWORK` | 默认不指定。可填已存在的自定义 bridge 网络名，网关可用 `http://qwen4-35b-a3b-w4a16:8000/v1` |
| `READY_TIMEOUT` | 1200 秒 |
| `RESTART_POLICY` | 可显式设为 `no` 或 `unless-stopped`。数据盘未保证开机先挂载时建议使用 `no` |

## 验收和复测

```bash
./deploy.sh verify
./deploy.sh verify --image --tools --full-window
./deploy.sh bench --input-tokens 512 --output-tokens 768 --concurrency 1 8 --repeat 2
./deploy.sh six
```

- `verify` 通过容器内的 8000 端口检查健康、模型和文本生成。可选测试使用合成色卡、模拟工具闭环和 130,944 入 + 128 出的满窗请求。满窗只检查长度。
- `bench` 记录首响、解码中位数、整批吞吐及重叠的流数。高负载测试请在空闲时运行。
- `six` 仅供分层缓存版。先首读 6 份独立合成材料，再各追问 384 个 token。核对检索编号、缓存增量、抢占和 6 条流的共同输出时长。脚本不清空已有前缀，多次运行时首读也可能命中。长输出仅校验开头的编号。统计量按引擎全局计数器做差，其他请求会影响结果。
- 看排队时同时看代理的长短等待数和 vLLM 的 `num_requests_waiting`。当引擎显示 0 条等待时，仍可能有请求留在入口。
- 详见[原机实测与统计口径](benchmarks/README.md)。博客标题的 685 tok/s 来自早期权重 `996e6ed` 的 8 路短测。脚本固定使用 `0ac5aee`，不把历史速度作为部署通过条件。

## 开发测试

在独立的 Python 3.11+ 环境中安装 aiohttp、tiktoken 和 Pillow 后执行 `python3 -m unittest discover -s tests -v`。默认使用模拟 Docker 和 HF，测试调度、补丁错误、容器归属和回退。可将 `QWEN_FIXTURES` 指向包含固定镜像 `vllm/` 源文件及 `model/` 元数据的目录，启用真实补丁和锁测试。也可设置 `MODEL_DIR` 指向含 `tokenization_qwen4.py` 和 `tiktoken.model` 的快照后运行 `python3 tests/check_loopback.py`。它用临时回环端口和模拟引擎验证代理与客户端协议，不测 GPU 性能。
