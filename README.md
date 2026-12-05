<p align="center"><img src="assets/netai-lab-logo.png" alt="NetAI-Lab" width="360"></p>

<h1 align="center">NetAI-Lab</h1>

<p align="center">
<em>「网络与人工智能」课程报告（选题 55）的实验代码与数据：每个数字都能重跑</em>
</p>

<p align="center">
<a href="https://github.com/Huster-LiShuangJia/NetAI-Lab/actions/workflows/test.yml"><img alt="tests" src="https://github.com/Huster-LiShuangJia/NetAI-Lab/actions/workflows/test.yml/badge.svg"></a>
<img alt="python" src="https://img.shields.io/badge/python-3.10%2B-blue">
<img alt="license" src="https://img.shields.io/badge/license-MIT-green">
</p>

这套代码配合同名课程报告《网络与人工智能的双向融合》使用：报告给结论，这里给能重跑的实验。五个实验里只有 E1 需要真实集群（两台带 RDMA 网卡的 8 卡服务器），其余四个在笔记本上几分钟跑完，不需要 GPU。

**先看效果**：下面四张图由本仓库的代码直接生成，命令见「一条命令复现」。

| 同一 AllReduce 走不同路径（E1） | 丢包对有效吞吐的影响（E2） |
|---|---|
| ![](figures/fig_e1_measured.png) | ![](figures/fig_e2_loss.png) |
| **等价多路径为什么分不均（E3）** | **NSL-KDD 异常检测：换分布外数据还剩多少（E4）** |
| ![](figures/fig_e3_ecmp.png) | ![](figures/fig_e4_anomaly.png) |

几个能直接用的事实：

- 跨机 RDMA 的 1 GiB AllReduce 达到 **47.9 GB/s**，是 400 Gb/s 链路速率的 96%；同样两台机器改走 25 Gb/s 的 TCP，只有 **2.90 GB/s**，差 16.5 倍。
- 丢包率 $10^{-2}$ 时，回退 N 帧让 64 MiB 消息有 **80.8%** 至少超时一次；选择重传只有 0.95%。
- 8 条流随机哈希到 8 条上行链路，期望有效带宽只有总容量的 **41%**。
- NSL-KDD 上监督模型同分布 F1 为 98%–99%，换到官方测试集掉 20–25 个百分点；**新攻击**的召回率只有 24%–44%，无监督方法能到 64%–73%。

## 五个实验

| 编号 | 问题 | 入口 | 需要什么 |
|---|---|---|---|
| E1 | 同一个 AllReduce 走机内 PCIe、跨机 400G RDMA、跨机 TCP 时，时延与带宽差多少 | `scripts/run_e1_collectives.sh` | 2 台带 RDMA 网卡的服务器 |
| E2 | 丢一个包，回退 N 帧要付多少代价；选择重传为什么不会 | `scripts/run_e2_transport.py` | 任意机器，约 30 秒 |
| E3 | 等价多路径（ECMP）为什么分不均；子流与逐包喷洒能救回多少 | `scripts/run_e3_ecmp.py` | CPU，约 4 秒 |
| E4 | NSL-KDD 上"榜上 F1 98%"的异常检测，换到分布外的新攻击还剩多少 | `scripts/run_e4_anomaly.py`（自动下载数据） | CPU + 20 MB 下载 |
| E5 | 每卡网络带宽要多大，梯度同步才藏得进反向计算 | `scripts/run_e5_scaling.py` | 任意机器，约 1 秒 |

## 安装

需要 Python 3.10 或更新版本。

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"     # 国内可用阿里云镜像：-i https://mirrors.aliyun.com/pypi/simple/
```

想重画图，先取一次字体（Noto Sans SC 体积大，没有放进仓库）：

```bash
python scripts/fetch_fonts.py          # 下载到 fonts/，约 18 MB
```

缺字体时图仍能画出来，但中文会退化成系统字体，可能显示成方块，脚本会打印一条警告。

跑 E1 的基准还需要 PyTorch：`pip install -e ".[bench]"`。

## 一条命令复现

```bash
python scripts/run_e2_transport.py     # 约 30 秒
python scripts/run_e3_ecmp.py
python scripts/run_e5_scaling.py
python scripts/run_e4_anomaly.py       # 首次运行自动下载 NSL-KDD（约 20 MB，存到 data/external/）
python -m pytest -q                    # 全部测试（约 7 秒）
```

用 `python -m pytest` 而不是裸 `pytest`，这样不安装包也能找到 `netai`。

E1 的跑法与两台机器的环境变量见 `scripts/e1.env.example`：

```bash
cp scripts/e1.env.example scripts/e1.env   # 填主机名、网卡名、GPU 编号
bash scripts/run_e1_collectives.sh
python scripts/e1_summarize.py             # 拟合 α-β，写 data/raw/alpha_beta.json
python scripts/plot_e1.py                  # 画图
```

原始测量结果已经随仓库发布，所以**没有集群也能验证 E1 的数字**：`e1_summarize.py` 直接读 `data/raw/` 重算 α-β 表。

## 能复用什么

| 想要 | 用这个 | 需要 |
|---|---|---|
| GBN / SR 的逐包仿真，做课程作业或对比课本公式 | `netai.sim.transport` | 纯 Python |
| ECMP 球入箱的解析解与蒙特卡洛 | `netai.sim.ecmp` | 纯 Python |
| α-β 模型、数据/张量并行的步时推演 | `netai.model` | 纯 Python |
| 一套可直接改的 matplotlib 论文图样式 | `netai.plot.style` | matplotlib |
| 集合通信基准（对齐 nccl-tests 指标） | `netai.bench.collective_bench` | torch + 多卡 |
| 每个实验的结论与局限 | `data/results/*/RESULTS.md` | 只读 |

当成库用，几行就够：

```python
from netai.sim.transport import Link, renewal_gbn

link = Link(rate_gbps=400, rtt_us=5, rto_us=100)        # 400 Gb/s，往返 5 μs，超时 100 μs
print(renewal_gbn(1e-3, link.R, link.rto_slots))        # 丢包 0.1% 时的稳态有效吞吐
```

`netai.sim` 与 `netai.model` 不依赖 torch，也不读写文件。

## 代码结构

```
netai/bench/    集合通信基准（指标定义与 NVIDIA nccl-tests 一致）
netai/model/    α-β 成本模型；数据并行 / 张量并行的步时推演
netai/sim/      RDMA 重传（逐包事件仿真）与 ECMP（解析 + 蒙特卡洛）
netai/ai4net/   NSL-KDD 异常检测实验
netai/plot/     全文统一的绘图样式（字体、配色、尺寸）
scripts/        每个实验一个入口，结果写 data/results/<实验名>/
tests/          公式与仿真的回归测试（含与课本 GBN/SR 公式、蒙特卡洛的对照）
data/hw_trend.csv       图 1 的厂商规格数据表（每行一台加速卡，附出处链接）
tools/build_release.py  打发布包：剔除机器相关文件、自动脱敏、再做泄漏检查
assets/                 项目标志（scripts/plot_logo.py 生成）
```

每个实验结果目录下都有 `RESULTS.md`，按"用意 / 怎么做 / 结果 / 说明什么 / 局限 / 复现命令"记录，报告正文的数字都能在里面找到出处。

## 数据与隐私

- `data/raw/` 是 E1 的原始测量输出，已脱敏：主机名换成 `node0`/`node1`，IP 换成 `x.x.x.x`，GPU UUID 换成 `GPU-0`，网卡名与固件版本换成 `<iface>`/`<hidden>`，绝对路径换成 `<path>`。
- `data/external/` 存放下载的数据集，不进仓库。
- 发布包由 `tools/build_release.py` 生成：先剔除 `scripts/e1.env` 这类只在某台机器上有意义的文件，再对整棵树跑一遍脱敏，最后扫描整包——只要还残留 IPv4、主机名、GPU UUID、RoCE GID、网卡名或绝对路径就拒绝打包，并列出命中位置。

## 引用

仓库里有 `CITATION.cff`，GitHub 的「Cite this repository」可直接导出 BibTeX。手写的话：

```bibtex
@misc{netailab2026,
  title  = {NetAI-Lab: reproducible experiments on networking and AI},
  author = {Li, Jia},
  year   = {2026},
  note   = {Code and data for the course report "网络与人工智能的双向融合"},
  url    = {https://github.com/Huster-LiShuangJia/NetAI-Lab}
}
```

## 许可

MIT，见 `LICENSE`。字体各有各的许可（Roboto 为 Apache-2.0，Noto Sans SC 与 Inconsolata 为 OFL），由 `scripts/fetch_fonts.py` 单独下载，不随本仓库分发。
