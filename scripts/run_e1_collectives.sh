#!/usr/bin/env bash
# E1: measure NCCL collectives on real paths (intra-node PCIe, inter-node RDMA,
# inter-node TCP) and the raw RDMA NIC (perftest).
#
# All site-specific values come from a config file (default: scripts/e1.env,
# git-ignored; copy scripts/e1.env.example). Node 0 is the machine running
# this script; node 1 is reached with ssh and needs the same Python
# environment plus a copy of the `netai` package in $NODE1_WORKDIR.
#
#   bash scripts/run_e1_collectives.sh [config]          # all steps
#   STEPS="intra rdma" bash scripts/run_e1_collectives.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
CFG="${1:-$HERE/e1.env}"
# shellcheck disable=SC1090
source "$CFG"
OUT="${OUT:-$REPO/data/raw}"
LOG="$OUT/logs"
mkdir -p "$OUT" "$LOG"
STEPS="${STEPS:-intra intra_rc rdma tcp tcp_mt perftest}"
TRIALS="${TRIALS:-5}"
SWEEP="--min-bytes 8 --max-bytes ${MAX_BYTES:-1G} --factor 2 --trials $TRIALS"
BENCH="-m netai.bench.collective_bench"

remote() { ssh -o BatchMode=yes "$NODE1_SSH" "$@"; }

# run a 2-rank job: rank 0 here, rank 1 on node 1
two_node() {  # label op extra_env_rank0 extra_env_rank1
  local label=$1 op=$2 env0=$3 env1=$4 port=$((29500 + RANDOM % 400))
  local common="MASTER_ADDR=$NODE0_BOOT_IP MASTER_PORT=$port WORLD_SIZE=2 LOCAL_RANK=0 NCCL_SOCKET_IFNAME=$BOOT_IFNAME NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET"
  remote "cd $NODE1_WORKDIR && env CUDA_VISIBLE_DEVICES=$NODE1_GPU RANK=1 $common $env1 timeout 900 $NODE1_PY $BENCH --op $op $SWEEP --label $label --out out/${label}_${op}.csv > logs/${label}_${op}_r1.log 2>&1" &
  local rpid=$!
  ( cd "$REPO" && env CUDA_VISIBLE_DEVICES="$NODE0_GPU" RANK=0 $common $env0 timeout 900 "$PY" $BENCH --op "$op" $SWEEP \
      --label "$label" --out "$OUT/${label}_${op}.csv" > "$LOG/${label}_${op}.log" 2>&1 )
  echo "$label $op: rank0 exit=$?"
  wait $rpid; echo "$label $op: rank1 exit=$?"
}

for step in $STEPS; do
  case $step in
    intra)      # two GPUs behind one PCIe switch on node 0
      ( cd "$REPO" && CUDA_VISIBLE_DEVICES="$NODE0_GPU_PAIR" NCCL_DEBUG=INFO timeout 900 "$PY" -m torch.distributed.run \
          --standalone --nproc_per_node=2 $BENCH --op all_reduce $SWEEP --label intra_pix \
          --out "$OUT/intra_pix_all_reduce.csv" > "$LOG/intra_pix_all_reduce.log" 2>&1 ); echo "intra exit=$?" ;;
    intra_rc)   # two GPUs on different PCIe switches (via the CPU root complex) on node 1
      remote "cd $NODE1_WORKDIR && CUDA_VISIBLE_DEVICES=$NODE1_GPU_PAIR_RC NCCL_DEBUG=INFO timeout 900 $NODE1_PY -m torch.distributed.run --standalone --nproc_per_node=2 $BENCH --op all_reduce $SWEEP --label intra_rc --out out/intra_rc_all_reduce.csv > logs/intra_rc_all_reduce.log 2>&1; echo intra_rc exit=\$?" ;;
    rdma)       # one GPU per node, GPUDirect RDMA over one RoCEv2 NIC each
      for op in all_reduce all_to_all; do
        two_node inter_rdma $op "NCCL_IB_HCA==$NODE0_HCA NCCL_IB_GID_INDEX=$GID_INDEX" "NCCL_IB_HCA==$NODE1_HCA NCCL_IB_GID_INDEX=$GID_INDEX"
      done ;;
    tcp)        # same GPUs, NCCL socket transport over the TCP management network
      two_node inter_tcp all_reduce "NCCL_IB_DISABLE=1" "NCCL_IB_DISABLE=1" ;;
    tcp_mt)     # TCP with 16 parallel streams
      two_node inter_tcp16 all_reduce "NCCL_IB_DISABLE=1 NCCL_SOCKET_NTHREADS=4 NCCL_NSOCKS_PERTHREAD=4" \
                                     "NCCL_IB_DISABLE=1 NCCL_SOCKET_NTHREADS=4 NCCL_NSOCKS_PERTHREAD=4" ;;
    perftest)   # raw NIC: RDMA write latency and bandwidth (host memory)
      remote "timeout 60 ib_write_lat -d $NODE1_HCA -x $GID_INDEX -F -p 18611 -s 8 -n 50000 > /dev/null 2>&1" &
      sleep 3; timeout 60 ib_write_lat -d "$NODE0_HCA" -x "$GID_INDEX" -F -p 18611 -s 8 -n 50000 "$NODE1_BOOT_IP" > "$LOG/perftest_write_lat.log" 2>&1; wait
      for q in 1 4; do
        remote "timeout 60 ib_write_bw -d $NODE1_HCA -x $GID_INDEX -F -p 18612 -q $q -a -n 2000 --report_gbits > /dev/null 2>&1" &
        sleep 3; timeout 90 ib_write_bw -d "$NODE0_HCA" -x "$GID_INDEX" -F -p 18612 -q $q -a -n 2000 --report_gbits "$NODE1_BOOT_IP" \
          > "$LOG/perftest_write_bw_q$q.log" 2>&1; wait
      done
      echo "perftest done" ;;
  esac
done

# fetch node-1 results (CSV + JSON metadata + logs)
scp -q -o BatchMode=yes "$NODE1_SSH:$NODE1_WORKDIR/out/*" "$OUT/" 2>/dev/null || true
scp -q -o BatchMode=yes "$NODE1_SSH:$NODE1_WORKDIR/logs/intra_rc*.log" "$LOG/" 2>/dev/null || true
echo "results in $OUT"
