# LyC Pipeline 命令速查表

## 安装

```bash
# 在 MIT 服务器上执行一次
echo 'source ~/project/LyC/code/lyc_aliases.sh' >> ~/.bashrc
source ~/.bashrc
```

---

## 监控

| 命令 | 说明 | 示例 |
|------|------|------|
| `sq` | 任务状态汇总（多少在跑/排队） | `sq` |
| `sqp` | 各 partition 跑了多少任务 | `sqp` |
| `sqn` | 正在用哪些节点 | `sqn` |
| `sqf` | 各 partition 空闲资源 | `sqf` |
| `lyc` | 以上全部一起显示 | `lyc` |

---

## Job 检查

所有命令**不写 job ID 自动用最新的 job**，也可以手动指定。

| 命令 | 说明 | 示例 |
|------|------|------|
| `jid` | 列出最近 3 天的 jobs | `jid` |
| `jid <id>` | 查看某个 job 的基本信息 | `jid 9989266` |
| `jprog` | 进度汇总（完成/运行/排队/失败） | `jprog` 或 `jprog 9989266` |
| `jfail` | 列出所有失败的 tasks（TIMEOUT/PREEMPTED 等） | `jfail` |
| `jfail-ids` | 只输出失败 task IDs（逗号分隔，可直接用于 `--array`） | `jfail-ids 9989266` |
| `jtime` | 正在运行的 tasks 的已用时间和节点 | `jtime` |
| `jerrors` | 找出哪些 task 的 log 里有报错 | `jerrors` |

---

## 日志

| 命令 | 说明 | 示例 |
|------|------|------|
| `jlog [id] [task]` | 查看某个 task 的 .out 日志（默认 task 0） | `jlog` / `jlog 9989266 42` |
| `jerr [id] [task]` | 查看 .err 日志最后 20 行（进度条在这里） | `jerr` / `jerr 9989266 42` |
| `logls [pattern]` | 列出最近的 log 文件，可按关键词过滤 | `logls` / `logls 9989266` |

### 日志管理

| 命令 | 说明 | 示例 |
|------|------|------|
| `logarchive <id>` | 把某个 job 的 logs 移到 `archived/` 子目录 | `logarchive 9989266` |
| `logarchive-snap <snap>` | 把某个 snapshot 的所有 logs 归档 | `logarchive-snap 121` |
| `logclean` | 删除所有 logs（会先确认） | `logclean` |

---

## 重跑失败任务

```bash
# 自动检测 job ID 和 NUM_TASKS
jretry compute_L.slurm 121

# 手动指定所有参数
jretry compute_L.slurm 121 9989266 498 24:00:00
```

参数说明：`jretry <slurm脚本> <snap> [job_id] [num_tasks_override] [time_limit]`

- `slurm脚本`：`compute_L.slurm` / `build_ics.slurm` / `run_colt.slurm`
- `snap`：snapshot 编号
- `job_id`：省略则自动检测最新 job
- `num_tasks_override`：省略则从 log 自动读取
- `time_limit`：默认 `24:00:00`

提交前会显示详情并要求确认。

---

## 数据检查

| 命令 | 说明 | 示例 |
|------|------|------|
| `jparts <snap>` | partial 结果文件数量和已处理 halo 数 | `jparts 121` |
| `runlist <snap>` | 各个 runlist 文件的 halo 数 | `runlist 121` |
| `nic <snap>` | IC 文件数量（step2 产出） | `nic 121` |
| `nout <snap>` | 输出文件数量（step3 产出） | `nout 121` |
| `colt-stats <snap>` | COLT 运行结果统计（OK/SKIP/FAIL） | `colt-stats 121` |

---

## Job 管理

| 命令 | 说明 | 示例 |
|------|------|------|
| `jtimelimit [id] <time>` | 修改时间限制 | `jtimelimit 24:00:00` / `jtimelimit 9989266 12:00:00` |
| `jpartition [id]` | 更新 partition（默认加上所有可用的） | `jpartition 9989266` |
| `jkill` | 取消自己所有 jobs | `jkill` |

---

## Pipeline 操作

| 命令 | 说明 | 示例 |
|------|------|------|
| `lyc-submit <snap>` | 提交完整 pipeline | `lyc-submit 121` |
| `lyc-submit <snap> --from step2` | 从某个 step 开始 | `lyc-submit 121 --from step3` |
| `lyc-merge <snap>` | 手动执行 merge 步骤 | `lyc-merge 121` |
| `cdp` | cd 到 pipeline 代码目录 | `cdp` |

---

## 构建 & 调试

| 命令 | 说明 | 示例 |
|------|------|------|
| `colt-build` | 重新编译 COLT（clean + make） | `colt-build` |
| `inode` | 申请一个交互式节点（8核, 16GB, 1小时） | `inode` |

---

## 典型工作流

```bash
# 1. 提交 pipeline
lyc-submit 121

# 2. 监控进度
lyc                # 总览
jprog              # 任务进度

# 3. 发现有失败的
jfail              # 看失败原因
jretry compute_L.slurm 121   # 一键重跑

# 4. step1b 全部完成后
lyc-merge 121      # 手动 merge（如果 chain 没触发）
lyc-submit 121 --from step2  # 继续 step2

# 5. 检查结果
jparts 121         # partial 文件
nic 121            # IC 文件数
nout 121           # 输出文件数
colt-stats 121     # COLT 成功率

# 6. 归档旧 logs
logarchive-snap 112   # 把 snap 112 的 logs 收起来

jflags <snap> — 查看 partial 结果的 flag 分布
jqueue [job_id] — 查看 RUNNING/PENDING 数量（默认最新 job）
用法：


jflags 121          # flag 分布
jqueue              # 最新 job 的队列状态
jqueue 10079274     # 指定 job

```