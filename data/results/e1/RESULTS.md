# E1 实测：集合通信在不同网络路径上的时延与带宽

## 用意
AI 训练对网络"要求高"到底高在哪？在两台同构 GPU 服务器上测同一个操作（NCCL AllReduce 等）走不同路径时的时延和带宽。路径包括机内 PCIe、跨机 400G RDMA、跨机 TCP。把课程里的"时延 = 固定开销 + 报文长度/带宽"落到真实数字上，并给 E5 推演提供实测参数。

## 怎么做
- 平台：两台服务器，各 8 × NVIDIA RTX 6000D（PCIe 5.0 x16，无 NVLink）和 2 × AMD EPYC 9575F（2 个 NUMA 节点）；每台 4 块 ConnectX-7，单口 400 Gb/s，RoCEv2，MTU 4096；每块网卡与 2 块 GPU 挂在同一 PCIe 交换芯片下。后端网络为三层路由。管理网为 2 × 25 Gb/s LACP 绑定，哈希策略 layer2+3。软件为 PyTorch 2.10、CUDA 13.0、NCCL 2.28.9。
- 工具：`netai/bench/collective_bench.py`，指标定义同 NVIDIA nccl-tests。algbw = 数据量 / 时间；busbw = algbw × 2(n−1)/n（AllReduce）或 × (n−1)/n（AllToAll）。消息从 8 B 到 1 GiB 按 2 倍递增，float32。每个尺寸做 3–5 次独立计时取中位数，每次计时连续跑若干轮，总时长约 0.25 s。
- 路径：
  1. 机内，同一 PCIe 交换芯片下两卡（topo 为 PIX）；
  2. 机内，经 CPU 根复合体两卡（NODE）；
  3. 跨机，每机 1 卡，GPUDirect RDMA 经 400G RoCE；
  4. 跨机，同样两卡，关闭 RDMA（NCCL_IB_DISABLE=1），走 TCP 管理网，单连接和 16 连接各测一次；
  5. 跨机 2 机 × 2 卡（第一台的两卡共用一块 400G 网卡）。
- 原始网卡（perftest 6.28）：ib_write_lat 8 B 测 5 万次；ib_write_bw 用 1 个和 4 个 QP 各扫一遍消息大小。数据走主机内存。
- 对照实验：改 NCCL 的通道数（NCCL_MIN/MAX_NCHANNELS、NCCL_NCHANNELS_PER_NET_PEER）和每连接 QP 数（NCCL_IB_QPS_PER_CONNECTION）。

## 结果

| 路径 | 物理链路 | 小消息时延（≤1 KiB AllReduce） | 1 GiB 总线带宽 | 占链路速率 |
|---|---|---|---|---|
| 机内，同交换芯片（PIX） | PCIe 5.0 x16 | 9.8 μs | 44.2 GB/s | 约 70%（按 63 GB/s 单向原始速率） |
| 机内，经根复合体（NODE） | PCIe 5.0 x16 | 10.1 μs | 43.8 GB/s | 同上 |
| 跨机 RDMA（RoCEv2，GPUDirect） | 400 Gb/s 以太网 | 22.1 μs | **47.9 GB/s（383 Gb/s）** | **96%** |
| 跨机 RDMA，2 机 × 2 卡（4 进程） | 同上，两卡共用网卡 | 22.2 μs | 47.1 GB/s | 94% |
| 跨机 TCP，1 条连接 | 2×25 Gb/s 绑定（单流只走一条 25G） | 42.3 μs | 2.90 GB/s（23.2 Gb/s） | 93%（按 25G） |
| 跨机 TCP，16 条连接 | 同上 | 42.4 μs | 1.73 GB/s | — |
| 跨机 RDMA AllToAll（默认） | 400 Gb/s | 21.0 μs | 24.4 GB/s | 49% |

α-β 拟合（64 MiB 以上消息，t = a + 总线字节/B）：RDMA B = 48.4 GB/s；机内 PIX B = 44.5 GB/s；TCP B = 2.90 GB/s。总线带宽达到峰值一半的消息长度：RDMA 4 MiB，机内 1 MiB，TCP 1 MiB。详见 `summary.csv` 和 `../../raw/alpha_beta.json`。

原始网卡（perftest，主机内存）：
- RDMA 写单向时延：典型 4.79 μs，99% 分位 4.87 μs，99.9% 分位 6.27 μs（8 B）。
- 带宽：4 个 QP 时，消息 ≥ 8 KiB 即达 387–392 Gb/s（线速的 98%）。1 个 QP 时，32–128 KiB 消息可达 388–391 Gb/s，≥ 256 KiB 的大消息只有 177–246 Gb/s，另外 8 次 1 MiB 重复测为 217–243 Gb/s。

通道数与 QP 数对照（跨机 RDMA，1 GiB）：

| 设置 | 操作 | 总线带宽 |
|---|---|---|
| 默认（多通道） | AllReduce | 47.9 GB/s |
| 只用 1 个通道 | AllReduce | 21.1 GB/s |
| 1 个通道 + 每连接 4 个 QP | AllReduce | 21.0 GB/s |
| 默认（每对端 2 个通道） | AllToAll | 24.4 GB/s |
| 每连接 4 个 QP | AllToAll | 24.4 GB/s |
| 每对端 8 个通道 | AllToAll | 33.7 GB/s（+38%） |

## 说明什么
1. 时延由两部分组成。小消息时（≤ 64 KiB）时间几乎不随长度变化：机内约 10 μs，跨机 RDMA 约 22 μs，跨机 TCP 约 42 μs，这是固定开销 α 在起作用。大消息时间随长度线性增长，带宽 β 起作用。所以梯度要分桶合并后再通信，张量并行的小消息则对 α 很敏感。
2. 网络的协议栈比链路速率更关键。同样两块 GPU，走 RDMA 跑到线速的 96%，小消息时延是 TCP 的一半。TCP 也跑到了它那条 25G 链路的 93%，带宽差距的主因是链路速率（400G 对 25G）。这台无 NVLink 的 PCIe 服务器上，跨机 RDMA 带宽（47.9 GB/s）甚至略高于机内两卡经 PCIe 直连（44.2 GB/s）。
3. 哈希式负载均衡对"少量大流"无效。管理网绑定按 layer2+3 哈希（只看 MAC/IP），同一对主机间的连接全部落在同一条 25G 成员链路上。把 TCP 连接从 1 条加到 16 条，带宽不升反降（2.90 → 1.73 GB/s）。这和数据中心 ECMP 按五元组哈希、AI 训练流量"流少而大"带来的冲突是同一类问题（见 E3）。
4. 要跑满 400G 需要端侧并行。单个 NCCL 通道只能到 21 GB/s（约 169 Gb/s）。默认多通道时达到 47.9 GB/s。AllToAll（MoE 专家并行常用）默认每个对端只用 2 个通道，只到 24.4 GB/s，改成 8 个通道升到 33.7 GB/s。单纯增加每连接 QP 数没有效果，说明这里的瓶颈在通道（GPU 侧线程块和代理线程），不在 QP。
5. 总线带宽反映的是瓶颈链路。2 机 × 2 卡时进程数翻倍，但环上最慢的一段仍是那块 400G 网卡，所以总线带宽基本不变（47.1 对 47.9 GB/s）。

## 局限
只有两台服务器，多机规模下的拥塞、ECMP 冲突和尾时延没有测，由 E2、E3 的仿真补充。

## 复现命令
```bash
cp scripts/e1.env.example scripts/e1.env    # 填入两台机器的 GPU、网卡和地址
bash scripts/run_e1_collectives.sh scripts/e1.env
python scripts/e1_summarize.py               # 生成 data/raw/alpha_beta.json 与本目录 summary.csv
```
