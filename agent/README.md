# Profiler Agent 数据工具

从仓库根目录按 [执行环境](ENVIRONMENT.md) 建立独立环境，然后运行：

```bash
mkdir -p tmp
.venv/bin/python -m agent --db tmp/evidence.sqlite index
.venv/bin/python -m agent --db tmp/evidence.sqlite list_runs
.venv/bin/python -m agent --db tmp/evidence.sqlite get_run_config '{"run_id":"3090-round02-20261201-01/002-encoder-b1-s128-fp16-graph-w100-p2"}'
.venv/bin/python -m agent --db tmp/evidence.sqlite summarize_trace '{"run_id":"3090-round02-20261201-01/054-encoder-b1-s128-fp16-profile-w100-p0"}'
.venv/bin/python -m agent --db tmp/evidence.sqlite compare_runs '{"baseline_id":"3090-round02-20261201-01/010-encoder-b1-s128-fp16-eager-w100-p2","treatment_id":"3090-round02-20261201-01/002-encoder-b1-s128-fp16-graph-w100-p2"}'
.venv/bin/python -m agent --db tmp/evidence.sqlite get_evidence '{"evidence_id":"3090-round02-20261201-01/002-encoder-b1-s128-fp16-graph-w100-p2/raw.csv"}'
.venv/bin/python -m unittest discover -s agent/tests -v
```

比较工具使用两个 ID 各自定位同配置、模式和预热次数的全部独立进程，逐进程从原 CSV 复算。返回进程 P50 中位数和范围、每进程 P95/P50、相对变化及其分母、固定提交链接和协议限制。已发布的 trace 只在索引中暴露摘要及原 trace 哈希。调用接口接受注册 ID，目录根和数据库由运维配置。

执行端已从原 CSV 复算二轮 55 个任务、45 个计时进程、9000 条采样，核对保存的统计与原数据。将 P00 正式批发布目录放到证据根后，可在 `index` 增加以下参数。目录与两批报告的相对路径保持一致。

```bash
--publication '{"root":"reports/protocol-retest-20261202","commit":"cc6703e5b621d5d30a3e3b7b9178a198086d5f7e","cohort":"3090-p00-20261202-02","prefix":"3090-p00-20261202-02"}'
```

联合导入在执行端复算得到 67 个任务、57 个计时进程和 11400 条采样。旧协议 FP16 编码器 replay 相对 eager 的 P50 中位数约低 54.91%，工具同时返回额外 Graph 预热和采样间检查、写入的限制。P00 对照约低 51.84%，返回模式准备仍不同的限制；两种协议的数据分别比较。
