#!/usr/bin/env bash
# Linux x86_64. Python, the tokenizer and the proxy dependencies come from the image.
set -Eeuo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
MODEL=ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound
REV=0ac5aee7779a5e2b0577361c0d7037beb6a22cd5
IMAGE=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
SITE=/usr/local/lib/python3.14/dist-packages
DATA_DIR=${DATA_DIR:-"$ROOT/data"}
MODEL_DIR=${MODEL_DIR:-"$DATA_DIR/models/${MODEL##*/}-${REV:0:7}"}
NAME=${CONTAINER_NAME:-qwen4-35b-a3b-w4a16}
PORT=${HOST_PORT:-8017}
MODE=${DEPLOY_MODE:-tiered}
TIMEOUT=${READY_TIMEOUT:-1200}
LABEL=org.qwen4-a10
ACTION=${1:-up}
if (( $# )); then shift; fi

usage() {
    cat <<'HELP'
用法  ./deploy.sh [命令]
  check             检查本机环境与磁盘，不拉取资源
  prepare           准备镜像、权重并验证补丁，不启停服务
  up                默认命令。准备并启动，已有同模式实例时复用
  status            查看显存、入口排队及 vLLM 指标
  logs              跟踪容器日志
  verify [选项]     文本验收，可加 --image --tools --full-window
  bench [选项]      流式压测，例如 --concurrency 1 8 --output-tokens 768 --repeat 2
  six               六份近 128K 材料的首读与追问，仅 tiered，空闲时执行
  start | stop      启停本仓库管理的容器
  switch 模式       在维护窗口重建，保留原容器。模式为 tiered 或 gpu-kv
  rollback          恢复上次 switch 保留的容器
  sources           显示固定的版本与目录
环境变量  DEPLOY_MODE=tiered|gpu-kv、DATA_DIR、MODEL_DIR、HOST_PORT、CONTAINER_NAME、
          DOCKER_NETWORK、RESTART_POLICY=no|unless-stopped、READY_TIMEOUT（秒）
HELP
}

die() { printf '错误  %s\n' "$*" >&2; exit 1; }
info() { printf '==> %s\n' "$*" >&2; }
case "$ACTION" in
    --help|-h|help) usage; exit 0 ;;
    sources) printf '%s\n' "$MODEL@$REV" "$IMAGE" "$MODEL_DIR" "$DATA_DIR"; exit 0 ;;
    switch) [[ $# == 1 ]] || die '请指定 tiered 或 gpu-kv'; MODE=$1; shift ;;
    check|prepare|up|status|logs|verify|bench|six|start|stop|rollback) ;;
    *) usage >&2; exit 2 ;;
esac
if [[ "$ACTION" != verify && "$ACTION" != bench && $# != 0 ]]; then die '命令参数过多'; fi
[[ "$MODE" == tiered || "$MODE" == gpu-kv ]] || die '未知部署模式'
[[ "$NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]+$ ]] || die '容器名称无效'
[[ "$PORT" =~ ^[1-9][0-9]{0,4}$ && "$PORT" -le 65535 ]] || die 'HOST_PORT 无效'
[[ "$TIMEOUT" =~ ^[1-9][0-9]*$ ]] || die 'READY_TIMEOUT 必须是正整数'
for path in "$DATA_DIR" "$MODEL_DIR" "$ROOT"; do
    [[ "$path" == /* && "$path" != *,* ]] || die '请使用不含逗号的绝对路径'
done
POLICY=${RESTART_POLICY:-no}
if [[ "$MODE" == tiered && -z "${RESTART_POLICY:-}" ]]; then POLICY=unless-stopped; fi
[[ "$POLICY" == no || "$POLICY" == unless-stopped ]] || die '重启策略无效'

# Match by exact name and deployment label. Never adopt the original manual installation.
lookup() {
    local names
    names=$(docker container ls -a --no-trunc --format '{{.ID}} {{.Names}}')
    awk -v name="$1" '$2 == name {print $1}' <<<"$names"
}
label() {
    docker inspect --format "{{index .Config.Labels \"$LABEL.$2\"}}" "$1"
}
running() {
    [[ $(docker inspect --format '{{.State.Running}}' "$1") == true ]]
}
managed() {
    [[ -n "$1" ]] || die "未找到容器 $NAME"
    [[ $(label "$1" service) == "$NAME" ]] || die "同名容器不属于本仓库，保留原状。请检查 CONTAINER_NAME"
}

check_host() {
    local platform
    platform=$(docker info --format '{{.OSType}}/{{.Architecture}}')
    [[ "$platform" == linux/x86_64 || "$platform" == linux/amd64 ]] || die "需要 Linux x86_64 Docker 主机，当前为 $platform"
    info "$platform，模式 $MODE，宿主机 127.0.0.1:$PORT"
    docker info --format 'Docker 数据目录 {{.DockerRootDir}}'
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
    fi
    if [[ -r /proc/meminfo ]]; then
        grep -E '^(MemTotal|MemAvailable):' /proc/meminfo
        if (( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) < 39845888 )); then
            info '宿主机内存低于实测容器上限 38 GiB，启动或长请求可能耗尽内存'
        fi
    fi
    if [[ -n "${DOCKER_NETWORK:-}" ]]; then
        docker network inspect "$DOCKER_NETWORK" >/dev/null
        [[ $(docker network inspect -f '{{.Driver}}' "$DOCKER_NETWORK") == bridge ]] || die '请指定自定义 bridge 网络'
    fi
    if [[ ! -s "$MODEL_DIR/model.safetensors.index.json" ]]; then
        command -v hf >/dev/null || die '请先安装 Hugging Face CLI 并确保当前用户能执行 hf download'
        hf download --help >/dev/null
    fi
    df -h "$DATA_DIR"
    info "模型快照 $MODEL_DIR，完整下载约 42.32 GB，另需镜像和缓存空间"
}

prepare() {
    local target partial free gpu available
    check_host
    if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
        docker pull --platform linux/amd64 "$IMAGE"
    fi
    gpu=$(docker run --rm --pull=never --network none --gpus device=0 \
        --entrypoint nvidia-smi "$IMAGE" --query-gpu=name,memory.total,memory.free --format=csv,noheader) ||
        die '容器看不到 GPU 0，请检查 NVIDIA 驱动及 NVIDIA Container Toolkit'
    info "容器 GPU 0  $gpu"
    [[ "$gpu" =~ (^|[[:space:]])A10, ]] || die '此配置针对单张 NVIDIA A10，请核对 GPU 0'
    if [[ "$ACTION" == up ]]; then
        available=$(awk -F, '{print int($3)}' <<< "$gpu")
        if (( available < 22000 )); then
            die "GPU 0 只剩 $available MiB，低于这套配置的实测占用。请先检查其他 GPU 进程"
        fi
    fi
    target=$MODEL_DIR
    if [[ ! -e "$MODEL_DIR" || ( -d "$MODEL_DIR" && -z $(ls -A "$MODEL_DIR") ) ]]; then
        mkdir -p "$(dirname "$MODEL_DIR")"
        partial="$MODEL_DIR.partial"
        if [[ ! -e "$partial" ]]; then
            free=$(df -Pk "$(dirname "$MODEL_DIR")" | awk 'END{print $4}')
            (( free >= 41332007 )) || die '目标盘剩余空间不足以存放模型快照'
        fi
        target=$partial
        HF_XET_CACHE="${HF_XET_CACHE:-$DATA_DIR/hf-xet}" hf download "$MODEL" --revision "$REV" --local-dir "$target"
    fi
    [[ -s "$target/model.safetensors.index.json" ]] || die "已有模型目录不完整，未覆盖 $target"
    info '在离线容器中核对 SHA-256 并生成补丁，完整读取权重可能需要几分钟'
    mkdir -p "$DATA_DIR/releases" "$DATA_DIR/cache/$MODE"
    release=$(mktemp -d "$DATA_DIR/releases/$MODE.XXXXXXXX")
    docker run --rm --pull=never --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
        --mount "type=bind,src=$target,dst=/model,readonly" \
        --mount "type=bind,src=$release,dst=/output" \
        --mount "type=bind,src=$ROOT/patches,dst=/kit/patches,readonly" \
        --mount "type=bind,src=$ROOT/scripts,dst=/kit/scripts,readonly" \
        --mount "type=bind,src=$ROOT/proxy,dst=/kit/proxy,readonly" \
        --entrypoint /usr/bin/python3 "$IMAGE" -B /kit/scripts/prepare.py "$MODE"
    [[ -s "$release/mounts" ]] || die '准备过程未生成挂载清单'
    if [[ "$target" != "$MODEL_DIR" ]]; then
        mv -T -- "$target" "$MODEL_DIR"
    fi
    info "已生成 $release"
}

create_container() {
    local file count=1 edge=768 pixels=589824 kv=2280000000
    local opts=(--pull=never --name "$NAME-candidate-$$" --restart=no
        --label "$LABEL.service=$NAME" --label "$LABEL.mode=$MODE" --label "$LABEL.previous=$current"
        --label "$LABEL.port=$PORT" --gpus device=0 --memory=38g --memory-swap=38g --shm-size=8g
        -p "127.0.0.1:$PORT:8000"
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_USE_RUST_FRONTEND=1
        -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64 -e TORCHINDUCTOR_COMPILE_THREADS=1
        --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly"
        --mount "type=bind,src=$DATA_DIR/cache/$MODE,dst=/root/.cache/vllm")
    if [[ -n "${DOCKER_NETWORK:-}" ]]; then opts+=(--network "$DOCKER_NETWORK"); fi
    for file in processor_config.json preprocessor_config.json; do
        opts+=(--mount "type=bind,src=$release/$file,dst=/model/$file,readonly")
    done
    while IFS= read -r file; do
        [[ "$file" == vllm/*.py && "$file" != *..* && -s "$release/$file" ]] || die "挂载清单无效 $file"
        opts+=(--mount "type=bind,src=$release/$file,dst=$SITE/$file,readonly")
    done < "$release/mounts"
    local cmd=(/model --served-model-name qwen4-35b-a3b --trust-remote-code)
    if [[ "$MODE" == tiered ]]; then
        count=4 edge=512 pixels=1048576 kv=1960837120
        opts+=(--entrypoint /usr/bin/python3 --mount "type=bind,src=$release/proxy,dst=/opt/qwen-proxy,readonly")
        cmd=(-B /opt/qwen-proxy/supervisor.py "${cmd[@]}" --host 127.0.0.1 --port 8001
            --enable-prefix-caching --long-prefill-token-threshold 512
            --attention-config '{"hisparse_config":{"device_buffer_size":4352}}'
            --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":{"connectors":[{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":10}},{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"CPUOffloadingSpec","cpu_bytes_to_use":2147483648,"blocks_per_chunk":1}}]}}')
    else
        opts+=(-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
        cmd+=(--disable-prefix-caching)
    fi
    cmd+=(--max-model-len 131072 --max-num-seqs 8 --max-num-batched-tokens 768
        --kv-cache-memory-bytes "$kv" --kv-cache-dtype fp8 --mamba-ssm-cache-dtype bfloat16
        --engram-config '{"cpu_offload":true,"disk_offload":true}'
        --cpu-offload-gb 2 --cpu-offload-params visual embed_tokens
        --speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
        --max-cudagraph-capture-size 16 --cudagraph-capture-sizes 2 4 8 16
        --limit-mm-per-prompt "{\"image\":{\"count\":$count,\"width\":$edge,\"height\":$edge},\"video\":0}"
        --mm-processor-kwargs "{\"size\":{\"shortest_edge\":65536,\"longest_edge\":$pixels}}"
        --safetensors-load-strategy lazy --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4)
    docker create "${opts[@]}" "$IMAGE" "${cmd[@]}"
}

probe() {
    local id=$1 script=$2
    shift 2
    docker exec -i "$id" /usr/bin/python3 -B - "$@" < "$ROOT/scripts/$script.py"
}
verify() {
    local id=$1
    shift
    probe "$id" verify "$@" --base-url http://127.0.0.1:8000
}

wait_ready() {
    local id=$1 port
    port=$(label "$id" port)
    info "等待编译和预热，最长 $TIMEOUT 秒"
    verify "$id" --wait "$TIMEOUT" || return 1
    if command -v curl >/dev/null; then
        curl --noproxy '*' -fsS --max-time 10 "http://127.0.0.1:$port/health" >/dev/null || return 1
    fi
    info "服务已就绪  http://127.0.0.1:$port/v1  模型 qwen4-35b-a3b"
}

# Refer to exact Docker IDs throughout the exchange. Keep each version's overlay intact.
restore() {
    local rc=$?
    trap - EXIT INT TERM HUP
    set +e
    info '新版本未通过启动或验收，正在恢复切换前的状态'
    docker logs --tail 35 "$candidate" >&2
    if running "$candidate"; then docker stop -t 45 "$candidate" >/dev/null; fi
    docker rename "$candidate" "$candidate_backup" || info "请核对容器 $candidate 的名称"
    if [[ -n "$current" ]]; then
        if [[ $(docker inspect --format '{{.Name}}' "$current") != "/$NAME" ]]; then
            docker rename "$current" "$NAME" || info "旧容器 ID 为 $current"
        fi
        if [[ "$was_running" == yes ]]; then
            if ! running "$current"; then docker start "$current" >/dev/null; fi
            wait_ready "$current" || info "旧容器 $current 暂未通过验收，请检查日志"
        fi
    fi
    info "已保留容器，可查看 docker logs $candidate"
    exit "$rc"
}

exchange() {
    was_running=no
    if [[ -n "$current" ]]; then
        backup="$NAME-previous-${current:0:12}"
        [[ -z $(lookup "$backup") ]] || die "备份名称被占用 $backup"
        if running "$current"; then was_running=yes; fi
    fi
    if [[ "$ACTION" == rollback ]]; then
        candidate=$(label "$current" previous)
        [[ "$candidate" =~ ^[a-f0-9]{64}$ ]] || die '没有上次切换保留的容器'
        candidate_backup="$NAME-previous-${candidate:0:12}"
        [[ $(lookup "$candidate_backup") == "$candidate" ]] || die '旧容器状态已变化，未执行回退'
        managed "$candidate"
        if running "$candidate"; then die '旧容器正在运行，未执行回退'; fi
    else
        candidate=$(create_container)
        [[ "$candidate" =~ ^[a-f0-9]{64}$ ]] || die '创建容器失败'
        candidate_backup="$NAME-failed-${candidate:0:12}"
    fi
    trap restore EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM HUP
    if [[ -n "$current" ]]; then
        if [[ "$was_running" == yes ]]; then docker stop -t 45 "$current" >/dev/null; fi
        docker rename "$current" "$backup"
    fi
    docker rename "$candidate" "$NAME"
    docker start "$candidate" >/dev/null
    wait_ready "$candidate"
    if [[ "$ACTION" != rollback ]]; then docker update --restart="$POLICY" "$candidate" >/dev/null; fi
    trap - EXIT INT TERM HUP
    if [[ -n "$current" ]]; then info "切换完成，已保留 $backup"; fi
}

case "$ACTION" in
    check|prepare|up|switch|rollback|start|stop)
        mkdir -p "$DATA_DIR"
        command -v flock >/dev/null || die '请安装 util-linux 提供的 flock'
        exec 9>"$DATA_DIR/.deploy.lock"
        flock -n 9 || die '此数据目录已有部署任务在运行'
        ;;
esac
case "$ACTION" in
    check) check_host; exit ;;
    prepare) prepare; exit ;;
esac
current=$(lookup "$NAME")
if [[ -n "$current" || "$ACTION" != up ]]; then managed "$current"; fi
case "$ACTION" in
    up|start)
        if [[ -z "$current" ]]; then
            prepare
            exchange
        else
            if [[ "$ACTION" == up && ( $(label "$current" mode) != "$MODE" || $(label "$current" port) != "$PORT" ) ]]; then
                die "已有容器的模式或端口不同，如要切换请在空闲时执行 ./deploy.sh switch $MODE"
            fi
            if ! running "$current"; then docker start "$current" >/dev/null; fi
            wait_ready "$current"
        fi ;;
    switch) prepare; exchange ;;
    rollback) exchange ;;
    stop) docker stop -t 45 "$current" ;;
    logs) docker logs --tail 80 --follow "$current" ;;
    status)
        docker container ls -a --filter "id=$current" --format '{{.Names}}  {{.Status}}  {{.Ports}}'
        info "运行模式 $(label "$current" mode)"
        running "$current" || die '容器已停机'
        docker exec "$current" nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
        probe "$current" status ;;
    verify) verify "$current" "$@" ;;
    bench) probe "$current" bench "$@" --base-url http://127.0.0.1:8000 ;;
    six)
        [[ $(label "$current" mode) == tiered ]] || die '六路近满窗测试仅适用于 tiered'
        probe "$current" six ;;
esac
