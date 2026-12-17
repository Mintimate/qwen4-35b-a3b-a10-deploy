# Qwen4-35B-A3B · 单卡 NVIDIA A10 部署方案

看到社区有人用 24 GB 显存的 RTX 3090 跑通了 `Qwen4-35B-A3B` 的 W4A16 量化版，考虑到 MoE 稀疏激活的架构很适合做分层部署，我也拿手头同为 24 GB 显存的单卡 NVIDIA A10 折腾了一套 Docker 部署方案。

一台 Linux x86_64 主机配一张空闲的 A10，即可直接运行 [W4A16 AutoRound 权重](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound/tree/0ac5aee7779a5e2b0577361c0d7037beb6a22cd5)（整套文件约 42.32 GB）与 [vLLM Qwen4 镜像](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)，同时保留 **128K 上下文、看图与 Tool Calling**。脚本默认启用**分层缓存 + 错峰入口代理**（`tiered`），也支持一键切换到**纯显存 KV 版**（`gpu-kv`）。

> 完整的权重拆解、显存调优过程与多轮压测记录，见实践详情博客：[单卡 A10 部署 Qwen4-35B-A3B 实践](https://www.mintimate.cn/2026/12/11/qwen4A10/)。

## 实测效果

把占近一半体积的 PLE 查找表放到 SSD 按需读取、低频/查表用的视觉塔和输入词表卸到主机内存、核心 MoE 专家与输出层留在显卡后，单张 24 GB A10 的实测表现如下：

| 实测场景 | `tiered` 分层缓存版（默认） | `gpu-kv` 显卡 KV 版 | 备注 |
| :--- | :--- | :--- | :--- |
| 短文本单路（512 入 / 768 出） | 解码 **125.95 tok/s**，端到端 **121.31 tok/s** | 解码 **133.53 tok/s**，端到端 **130.11 tok/s** | `gpu-kv` 吞吐最高，结构最简 |
| 短文本 8 路并发（512 入 / 768 出） | 整卡 **646.26 tok/s**（28 vCPU 新机 **674.87 tok/s**） | 整卡 **685.75 tok/s**（每路中位数 94～96 tok/s） | 并发从 1 扩到 8，吞吐约 5.3 倍 |
| 单路近 128K（130,420 入 / 384 出） | 首读 **42.86 秒** → 追问 **0.60 秒**（解码 112～113 tok/s） | 满窗首字约 **30.2 秒**（解码 123.7 tok/s） | 适合代码 Agent 反复改同一仓库 |
| 6 路近 128K 追问（各约 130K 入 / 384 出） | 6 路并行输出，整卡 **198.37 tok/s**（新机 **286.28 tok/s**） | 显存 KV 池估算容量约 17.6 万 token | 77.68 万输入 token 命中前缀，零抢占 |
| 显存与主机内存占用 | 显存 18.73 + 1.83 GiB；内存 13.78 GiB | 显存 18.69 + 2.12 GiB；内存 1.78 GiB | 19.07 GiB PLE 表留在 SSD 按需读取 |

![Qwen4-35B-A3B 在单卡 A10 上的权重与三层缓存分工](assets/weights-and-cache.webp)

![6 份各约 13 万 token 长文冷启动与缓存复用并行输出对比](assets/six-documents-two-rounds.webp)

> 更详细的原机压测数据、辅助池对照试验与统计口径见 [benchmarks/README.md](benchmarks/README.md)，完整图文拆解见 [实践详情博客](https://www.mintimate.cn/2026/12/11/qwen4A10/)。表格里 `gpu-kv` 的 133.53 / 685.75 tok/s 来自早期权重 `996e6ed`；本仓库脚本固定拉取修复 MTP 后的 `0ac5aee` 版本。

## 让 AI 帮你部署

如果你在目标 Linux 服务器（或已配置好 SSH 的本机）使用 Codex、Claude Code、WorkBuddy 等能操作终端的 Agent，可以直接把下面这段提示词复制给它，让它按本仓库脚本完成环境体检、部署与验收：

~~~text
请帮我在当前 Linux x86_64 服务器上，按仓库脚本部署单卡 NVIDIA A10 版 Qwen4-35B-A3B，并完成基础验收。

仓库地址：https://github.com/Mintimate/qwen4-35b-a3b-a10-deploy
实践详情：https://www.mintimate.cn/2026/12/11/qwen4A10/

请严格按以下步骤执行：
1. 先检查当前目录是否已有该仓库；没有则先克隆到本地，并通读 README.md 和 deploy.sh，不要手写一套独立的 docker run 命令。
2. 检查前置环境：nvidia-smi 确认 GPU 0 空闲且显存约 24 GB，确认 Docker、NVIDIA Container Toolkit、hf download 和目标数据盘挂载点正常，查看可用磁盘空间（权重约 42.32 GB，另需留出镜像与编译缓存空间）以及 8017 端口与同名容器是否被占用。
3. 执行下载或启动前，先向我确认三件事：
   - DATA_DIR 放在哪个数据盘路径（如已有 0ac5aee 模型目录，是否设置 MODEL_DIR 复用）；
   - 部署模式选默认的 tiered（分层缓存 + 错峰代理，适合代码 Agent 反复读长上下文）还是 gpu-kv（纯显存 KV，适合短对话）；
   - 是否需要通过 DOCKER_NETWORK 接入现有网关网络，或调整 HOST_PORT。
4. 确认后设置对应环境变量，依次执行 ./deploy.sh check、./deploy.sh up 和 ./deploy.sh status。
   - 不要修改现有网关、系统驱动或全局 Docker 配置；
   - 如检测到同名手动容器或 GPU 已被占用，立即停止并报告，不要强行停掉已有服务。
5. 服务就绪后运行 ./deploy.sh verify（如我需要再追加 --image --tools --full-window），核对健康检查、/v1/models 里的 131072 窗口、CPU 卸载量（应为 1.78 GiB）以及基础问答结果。

遇到依赖缺失、磁盘空间不足、网络拉取失败或需要 sudo 权限时，请说明原因并给我具体确认步骤，不要擅自改动系统配置。
全部完成后，向我汇总：实际使用的 DATA_DIR/MODEL_DIR、运行模式、本机接口地址（默认 http://127.0.0.1:8017/v1）、模型名 qwen4-35b-a3b、显存占用以及逐项验收结果。
~~~

## 首次启动

在目标机器的仓库根目录执行下面三条命令即可完成环境检查、下载校验与启动。当前账号需能调用本机 Docker、`hf download` 并写入数据盘，且宿主机已配置好显卡驱动与 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)。宿主机只需要 Bash、常用 GNU 工具和 `flock`，Python、vLLM 与入口代理的依赖全部复用容器镜像内部环境。

```bash
./deploy.sh check
./deploy.sh up
./deploy.sh status
```

直接执行 `./deploy.sh` 也会自动准备并启动默认的 `tiered` 模式。仓库默认把模型和运行缓存放在 `./data` 下；**如果仓库不在大容量数据盘上，请先设置下面的环境变量**，后续管理命令沿用同一路径（不要把尚未挂载的数据盘目录当普通文件夹写入）：

```bash
export DATA_DIR=/srv/qwen4-a10
# 如果已经手动下载过 0ac5aee 完整模型目录，可直接指定复用
# export MODEL_DIR=/srv/models/Qwen4-35B-A3B-W4A16-AutoRound-0ac5aee
```

原机实测环境为 Ubuntu 22.04.5、驱动 `580.126.20`、12 vCPU、约 42 GiB 内存与 200 GiB SSD；容器限制 38 GiB 内存、8 GiB 共享内存（`--shm-size=8g`）。整套权重文件约 42.32 GB，另需给 Docker 镜像、下载临时目录和算子编译缓存留出空间（注意 Docker 根目录与数据盘可能分属不同分区），首次运行需要能够访问 Docker Hub 与 Hugging Face。

几个首次部署的细节说明：

- `check` 会检查 Docker 架构、磁盘余量和主机可见 GPU；首次准备阶段会先拉取固定镜像验证容器内的 GPU 0，确认无误再开始下载权重。
- `up` 会先下载到同盘的 `.partial` 目录，中断后可直接重跑续传；按[固定校验清单](scripts/model.sha256)核对完 37 个文件后才移入正式目录。已有完整目录会就地只读校验（要求独立的普通文件目录，不能直接挂载含符号链接的 HF 缓存目录）。镜像与权重都在本地时支持完全离线启动。
- 准备步骤会在断网的临时容器内校验权重、对固定源码应用补丁并做语法检查；推理容器启用 `--trust-remote-code`，以只读方式挂载模型和补丁文件，请勿删掉运行中容器依赖的模型目录和 `releases/` 子目录。
- 首次启动包含算子编译与 CUDA Graph 捕获，需要耐心等待。脚本默认给健康检查留了 1,200 秒，就绪后会自动核对模型名、131,072 窗口并跑一道基础问答；若宿主机装有 `curl`，也会顺带检查映射端口，验收通过后才设置最终重启策略。
- 如果宿主机上已有同名手动容器，脚本会直接退出，避免两个模型抢占同一张显卡；脚本也不会改动现有网关、系统驱动或 Docker 配置。

## 发一条请求

服务默认仅监听宿主机回环地址 `http://127.0.0.1:8017/v1`，模型名为 `qwen4-35b-a3b`。容器内不带鉴权，需要对外暴露时建议通过受信任的自定义 Docker 网络接入网关。

```bash
curl -fsS http://127.0.0.1:8017/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"37 加 58 等于多少？只回复数字。"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":32,"temperature":0}'
```

## 两种模式

| 配置项 | `tiered`（默认） | `gpu-kv` |
| :--- | :--- | :--- |
| 适用场景 | 代码 Agent 反复追问长上下文、多项目切换 | 日常短对话、看图，偶尔读一篇长文 |
| 显存 KV 缓存预算 | 1,960,837,120 字节（约 1.83 GiB） | 2,280,000,000 字节（约 2.12 GiB） |
| 主机内存缓存池 | 主 KV 10 GiB + 索引及 31 组循环状态 2 GiB | 不额外分配内存 KV 池 |
| 前缀缓存（Prefix Caching） | 开启 | 关闭 |
| 容器内请求入口 | 8000 错峰代理 → `127.0.0.1:8001` vLLM | 8000 直连 vLLM |
| 静态图输入上限 | 含历史消息最多 4 张，共享 1,024 视觉 token | 单张，面积上限 `768 × 768` |
| 验收后的重启策略 | `unless-stopped` | `no` |

两种模式共用同一套 `0ac5aee` 权重，都开启单步 MTP、FP8 KV 和 BF16 循环状态；约 1.78 GiB 的视觉塔与输入词表卸载到主机内存，19.07 GiB 的 PLE 查找表从 SSD 按需读取；单条请求输入加输出上限均为 131,072 token，调度并发上限为 8 路。想直接部署显卡 KV 版，首次执行 `DEPLOY_MODE=gpu-kv ./deploy.sh up` 即可。

`tiered` 模式下的[补丁](patches/)负责分批回取缓存、优先回收已有内存副本的显存页、同步备份索引与 31 组循环状态，以及修复异步恢复时的锁释放逻辑；[入口代理](proxy/admission.py)则会结合请求长度、序列名额和显存块预算错峰放行。**如果要复测 6 路长文并行吐字，请使用流式请求（`stream=true`）并设 `n=1`**，这样代理在看到首段有效输出后就会立刻放行下一条长请求，而非流式长请求通常只能等上一条完全结束。另外，6 份全新长文同时到达时，最后一条曾等过 243.59 秒，网关和客户端务必留足读超时。

## 管理和切换

```bash
./deploy.sh sources                  # 查看固定的模型版本、镜像摘要和存储路径
./deploy.sh prepare                  # 仅预下载、校验并试打补丁，不启停服务
./deploy.sh logs                     # 跟踪容器日志，Ctrl+C 退出
./deploy.sh status                   # 查看 GPU 占用、入口代理等待与引擎队列
./deploy.sh stop
./deploy.sh start
```

`up` 会直接复用已有的同模式、同端口托管容器；如果需要应用配置改动或切换运行模式，请使用 `switch`。**切换过程会短暂中断服务并清空内存里的前缀缓存**，建议先在网关侧暂停新请求，用 `status` 确认代理和引擎都没有在途请求后再执行：

```bash
./deploy.sh switch gpu-kv
# ./deploy.sh switch tiered
# ./deploy.sh rollback
```

`switch` 会重新校验文件并创建独立的运行目录，等新容器就绪前再停掉旧容器。如果新容器启动或基础验收失败，脚本会自动尝试恢复旧容器的名称和运行状态，并保留失败容器方便查日志；切换成功后旧容器也会留着，随时可以用 `rollback` 按记录的容器 ID 切回上一版。遇到断电或强制中断脚本时，先用 `docker ps -a` 确认容器现状即可。

按需在启动或切换前导出环境变量（脚本不会自动读取 `.env` 文件）：

| 环境变量 | 默认值与说明 |
| :--- | :--- |
| `DATA_DIR` | 默认仓库下的 `data`，建议在数据盘上使用绝对路径 |
| `MODEL_DIR` | 默认使用 `DATA_DIR/models` 下带版本号的模型目录 |
| `CONTAINER_NAME` | `qwen4-35b-a3b-w4a16` |
| `HOST_PORT` | `8017` |
| `DOCKER_NETWORK` | 默认不加入额外网络；填入已存在的自定义 bridge 网络名后，网关可直接填 `http://qwen4-35b-a3b-w4a16:8000/v1` |
| `READY_TIMEOUT` | `1200` 秒 |
| `RESTART_POLICY` | 可显式指定 `no` 或 `unless-stopped`；如果开机不保证数据盘先于 Docker 挂载，建议设为 `no` |

## 验收和复测

```bash
./deploy.sh verify
./deploy.sh verify --image --tools --full-window
./deploy.sh bench --input-tokens 512 --output-tokens 768 --concurrency 1 8 --repeat 2
./deploy.sh six
```

- `verify` 通过容器内 8000 端口检查健康状态、模型列表与基础文本生成；加上可选参数后，会依次跑合成色卡看图、模拟工具调用闭环，以及 130,944 入 + 128 出的 128K 满窗长度验收。
- `bench` 记录首字响应、单路解码中位数、整卡输出吞吐和并行重叠流数，高并发压测请在机器空闲时执行。
- `six` 仅适用于 `tiered` 模式：先冷读 6 份各约 13 万 token 的独立合成文档提取埋入编号，再保留原文各追问 384 个 token，核对检索准确率、前缀命中增量、抢占次数与 6 条流并行吐字的重叠时长。脚本不会主动清空已有缓存，重复跑时首轮也可能直接命中；统计量基于引擎全局计数器做差，测试期间建议不要混入其他流量。
- 排查排队时要同时看入口代理的长短队列和 vLLM 的 `num_requests_waiting`：引擎显示 0 条等待时，请求可能还停在入口代理处排队。

## 开发测试

在独立的 Python 3.11+ 环境中安装 `aiohttp`、`tiktoken` 和 `Pillow` 后，运行：

```bash
python3 -m unittest discover -s tests -v
```

默认用例使用模拟的 Docker 与 HF 环境，覆盖调度逻辑、补丁异常处理、容器归属判断和失败回退流程。如果把 `QWEN_FIXTURES` 指向包含固定镜像 `vllm/` 源文件与 `model/` 元数据的目录，会额外启用真实补丁与锁管理测试；将 `MODEL_DIR` 指向包含 `tokenization_qwen4.py` 和 `tiktoken.model` 的模型目录后，还可以运行 `python3 tests/check_loopback.py`，在本地临时回环端口用模拟引擎验证入口代理和客户端协议（不消耗 GPU）。
