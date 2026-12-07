# LMCache 0.5.6：PR 审批与 HCU 测试

仅验证目标分支 `v0.5.6_dev`。有贴标签权限的维护者审核当前提交后，手动添加 **`runci`**。打开、追加提交、重开 PR 和其他标签不启动本流水线。测新提交或重跑，需要摘掉标签、审核后重新贴。不要允许机器人或使用个人令牌的自动化代贴这个标签。

| Job | ARC runner（单个池名） | 内容 |
| --- | --- | --- |
| 审批 / 汇总 | `hygon-cpu` | 不检出或运行 PR 代码。审批同时核对当前标签、PR 状态、打标事件的 base/head 和 GitHub 测试合并提交的两个父 SHA。 |
| 构建 | `hygon-build` | 在固定镜像中为获批合并提交构建一次 overlay wheel；在源码目录外安装、自测，保存 SHA256、源 SHA 和 JUnit。 |
| HCU 单测 | `hygon-bw1100-1card` | 只分配 1 卡，检查 HIP 计算、MP connector 和 PR 自带 pytest，不启动模型。 |
| Qwen 模型 | `hygon-bw1100-2card` | In-process TP2，分别使用 CPU 和 LocalDisk 配置。 |

PR 和 weekly 按同一个卡数规则生成 runner label：默认前缀 `hygon-bw1100` 加 `-1card`、`-2card` 或 `-8card`。例如 Qwen3.5-0.8B 分配 1 卡，35B-A3B 分配 2 卡，GLM-5.1 INT4 分配 8 卡。编译不占卡，继续使用 `hygon-build`，审批/汇总用 `hygon-cpu`。默认无需设置变量；平台更换到已批准、兼容且隔离的同规格池时，管理员可设置仓库 Actions 变量 `LMCACHE_V056_HCU_POOL_PREFIX`（只填前缀，不带卡数）。PR 的 `runci` 是审批标签，与 runner label 无关。

按 [lightop 的 CI](https://github.com/HYGON-AI/lightop/blob/master/.github/workflows/pr-test.yml) 分工：`hygon-build` 在固定镜像内构建一次 wheel，后续 HCU job 下载同一份 artifact，不需要另设构建池变量。版本验证先在 GitHub 托管 runner 上确认目标是已合入 `v0.5.6_dev` 的 PR 的确切提交，之后构建、单测和模型都用这个 SHA，不扫描共享 home 或要求改变集群挂载。直接 push 的未合入提交不进入这条版本通道。未合入的 PR 仍走独立的 `runci` 审批及 Pod 隔离检查。

模型使用开发文档第 241 版指令。单节点用例检查服务注册和两次真实推理；不能把 HTTP 成功当作磁盘命中或精度达标。

## 上线前

Qwen 默认只读目录是 `/public/opendas/DL_DATA/llm-models/qwen3/Qwen3-8B`；平台挂载路径不同时才需设置 `LMCACHE_V056_QWEN_MODEL` 覆盖。

Weekly 也可用 `LMCACHE_V056_GLM_MODEL`、`LMCACHE_V056_Q35_SMALL_MODEL` 和 `LMCACHE_V056_Q35_MOE_MODEL` 指定 Pod 内已经挂载的只读模型绝对路径。这些变量只选目录，不会创建挂载或下载权重。

1. 将受信的可复用工作流 `.github/workflows/hcu-v056.yml` 及 `ci/hcu_v056/` 合入 **`v0.5.6_dev`**。将本分支的薄入口 `.github/workflows/pr-test-hcu-v056.yml` 单独审查、同步至受保护的**默认分支 main**；它只匹配 `v0.5.6_dev`。仅推送提案分支不会启用此入口。参考 [GitHub 的 pull_request_target 事件说明](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#pull_request_target)。
2. 固定镜像 `42.228.13.241:5000/hcu/base_env/vllm:0.28.1-ubuntu22.04-dtk2610-py3.12-sf_b075-20261114-1013@sha256:dddc90925d5562c930ee875b526ff51b39ac1c4a41e7374b85d70ec1d7b7bc7c` 自带匹配的 vLLM、HIP PyTorch 和已编译的 LMCache。由 kubelet/CRI 拉取，不在 job 内启动 Docker；若需要认证，使用平台预配的 imagePullSecrets。模型目录使用只读挂载。
3. 只有在组织确认这几个池对公开 PR 隔离后才启用。所有容器均不得暴露用户家目录（即使只读）、生产凭据、宿主套接字或他人可写的任务缓存。挂载由平台配置；若 Pod 能看到共享 home，流水线会拒绝执行 PR 代码，请平台调整隔离，不要关闭检查。构建产物在 jobs 间用 Actions artifact 传递。
4. 保护默认分支、版本分支和 CI 代码；runner group 限制到受信的 `HYGON-AI/LMCache-das/.github/workflows/hcu-v056.yml@refs/heads/v0.5.6_dev`，不能只靠 label 控制谁能使用集群。若仓库其他 workflows 仍自动监听 PR，它们不受本入口控制。确认没有需要关闭的旁路后，用新的目标分支 PR 验证“不打标不运行、贴 runci 仅测本次 SHA、新 push 不继承批准”。不要把标签审批或默认分支的 check 当作 PR head 已成功通过硬件测试。

## 上游包（只发布一次，不是容器镜像）

固定 [LMCache v0.5.6 的 commit 源码包](https://codeload.github.com/LMCache/LMCache/tar.gz/3e11e10812b448142c6cdb177a3058652bd826fa)，SHA256 为 `6cbc61020b30609edec743a6c81c0a7ed91f1b5c081bbc513d75d0a01ee5b75e`。在维护节点执行 `bash ci/hcu_v056/stage-upstream.sh /path/to/lmcache-0.5.6-3e11e108.tar.gz`。脚本校验后原子发布，不覆盖旧文件；同内容可重复执行。目标为 `/ci_public/lmcache-das/assets/upstream/lmcache-0.5.6-3e11e108.tar.gz`。

单卡业务测试需要只读挂载上述源码包，校验后只导入其测试夹具；不重新编上游、不安装 grpcio-tools。运行时和模型均使用锁定镜像里已编译好的 `lmcache 0.5.6+dtk2610.torch2110.2610221358.g3e11e1`。先核对版本和原生扩展，再把已安装的模块复制到作业私有 venv，避免补丁 CLI 写到镜像基础环境。HCU 适配 wheel 每轮编一次。运行用户须能在容器内解析到用户名；不需要 root，也不应挂宿主机的 /etc/passwd。

## 业务回归与 weekly

单测使用开发版本分支自己的 `tests/`，复用固定 0.5.6 源码的 fixtures，不沿用 0.4.2 的 159 项基线、禁用清单或旧测试文件。记录收集清单、实际 JUnit，拒绝空套件和未执行的测试。

PR: Qwen3-8B TP2 in-process CPU 和 LocalDisk。Weekly: 相同两项、Qwen3-8B MP TP8、GLM-5.1 INT4 MP TP8（CPU、CPU+FS）、Qwen3.5-0.8B MP TP1 和 35B-A3B MP TP2。磁盘用例优先在 /local_disk 创建私有临时目录；若不可用，可使用 RUNNER_TEMP 所在的独立可写 ext4/xfs 挂载（至少 10 GiB 空闲，不回退到容器根层、tmpfs 或 NFS）。服务只绑定容器内回环。模型按文档启动并做请求检查，不执行旧 OpenCompass/CMMLU 场景。DeepSeek INT8 MP TP16 使用 deepseek-tp16.sh，在两个各有 8 张 HCU 且可互通的隔离节点分别指定 rank；未接双节点调度，单节点 weekly 不能代表它通过。

### 2026-12-01 节点实测记录（非 GitHub Actions 结果）

测例版本 `b160eb9`。业务单测 83/83 通过且无跳过。下面每个推理通过的配置均有独立 JUnit、两次真实请求及退出码 0；命中率是两次请求的汇总指标，不是精度指标。

| 模型配置 | 实测结果 |
| --- | --- |
| Qwen3-8B TP2，In-process CPU / LocalDisk | 两个配置都通过推理；重复请求的 LMCache 命中 token 都是 0。 |
| Qwen3-8B TP8，MP | 推理通过；vLLM 本地前缀命中率 48.4%，外部前缀命中率 0%。 |
| GLM-5.1 INT4 TP8，MP CPU | 推理通过；重复请求从 LMCache 取回 1,280 个 token。 |
| GLM-5.1 INT4 TP8，MP CPU+FS | 推理通过；观察到约 75 MiB 落盘。重复请求命中 5 个 L1 块、0 个 L2 块，未验证从磁盘读取。 |
| Qwen3.5-0.8B TP1 / 35B-A3B TP2，MP | 单卡环境准备期间为 CI 让卡，未产生模型 JUnit；双卡未执行。两项均待验证。 |
| DeepSeek-R1 INT8 TP16，MP | 未进行双机验证。 |

### 0.5.6 Weekly：DeepSeek 八卡 MP CPU 缓存精度

向 `v0.5.6_dev` 的非草稿、打开的 PR 加 **`runci`** 才运行普通 PR 检查。
完整 Weekly（包括 DeepSeek）由默认分支 `main` 的 `schedule-hcu-v056.yml`
在每周一北京时间 02:00 定时调用，不需要 PR 或标签。它一次解析并固定
`v0.5.6_dev` 已合入的 SHA；所有单测和模型测例测试同一版本。PR 打标签不会触发 Weekly。

DeepSeek 使用单节点 TP8 的 R1-0528-Channel-INT8-w8a8，不是旧版 W4A8，
也不是双节点 TP16。使用 LMCacheMPConnector 和同一 pod 内的 MP 服务（20 GiB CPU L1，
LRU），FLASHMLA + fp8_e4m3，关闭 vLLM 原生 prefix caching。同一输入请求两次；
要求两次都生成 token，且第二次外部命中计数增加，记录到 mp-reuse.json。
本项不验证 LocalDisk；Qwen 的磁盘用例不变。nmz2 实测为 4096 上下文、单序列；
正式 Weekly 保留 131072 上下文、16384 batched tokens、64 序列，支持原有长提示词。
结束时沿用补丁卸载流程。

独立的 CPU 环境运行 OpenCompass 0.5.5；不更换 HCU 镜像里的 vLLM 或 PyTorch。
评测环境和断网评分镜像固定存放在 `/ci_public/lmcache-v056-offline/oc-0.5.5-r1/`。
Weekly 的 `hygon-build` CPU job 只读此目录，按仓库内 `weekly-oc-lock.json` 的 SHA256
逐个校验，再通过本次 run 的 artifacts 送给推理、评分 job。缺包或校验失败即报错，
不回退到 GitHub、PyPI、Docker Hub 或 apt。归档包含 Python 3.11.13、CPU PyTorch、
OpenCompass、HumanEval、锁定的 EvalPlus 源码以及安装清单；评分容器仅按锁定镜像 ID 启动。
只有更换版本才需要维护者重新制包（`stage-oc-env.sh`、`weekly-score.Dockerfile`），
发布到新的目录并更新仓库锁；不覆盖旧版。定时和从 main 手动启动使用相同的离线包。
复用共享盘上的 HumanEval、GSM8K、CMMLU computer_science 数据及旧测试工具的长前缀。
HCU 只推理，HumanEval 评分在 GitHub 托管 CPU 的断网容器内执行。
报告检查完整题数 164 / 1319 / 204；HumanEval pass@1 和 GSM8K accuracy 各自 ≥70，
CMMLU 本次记录实分，不把旧 W4A8 分数当新模型基线。服务、缓存证据和最后的分数分别
保存在 `weekly-deepseek-service`、`weekly-deepseek-scores` artifacts。
