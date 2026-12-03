# WSL 跨盘证据快照复核

将准备好的证据留在 Windows 挂载盘时，WSL 中单次完整快照复核的中位数从 4.89 秒降到 0.48 秒。同一版代码在相同资料上轮流使用逐路径解析和目录句柄两种读法，每种读法各运行三次。两种读法生成的字节级保护指纹与可移植评测指纹分别一致。[WSL 跨盘原始计时](../agent/p87-evidence/wsl-mounted.json) · [复算摘要](../agent/p87-evidence/summary.json)

| 证据位置与环境 | 逐路径读法中位数 | 默认读法中位数 |
| --- | ---: | ---: |
| WSL，Windows 挂载盘 | 4,886.028 ms | 475.695 ms |
| WSL，Linux 本地文件系统 | 51.710 ms | 43.207 ms |
| Windows，本地文件系统，两列均使用逐路径读法 | 145.953 ms | 153.794 ms |

快照仍逐字节读取每个登记文件。同一目录下的一组文件复用已经打开的父目录，缩短重复的路径解析。遇到符号链接时先解析并核对目标位于证据根内，再按已确认的目标打开。测试保留了同大小、同修改时间篡改检测，并覆盖证据根内链接、越界链接和读取途中替换目录。Windows 沿用逐路径读法。[Windows 指纹核验](../agent/p87-evidence/windows.json) · [WSL 本地文件系统指纹核验](../agent/p87-evidence/wsl-local.json)

上轮在 WSL 跨盘服务中复测双槽 FIFO，第二个任务达到 4 秒排队期限时，首个任务仍未结束。这轮在同一路径上重跑同一套 HTTP 和模型协议替身，第二个任务等候约 1.01 秒便启动，证据槽仍在执行。该请求返回登记的 kernel 事件数。缺证任务仍返回指定 Trace 的 SM 占用率缺证回执。[上轮跨盘回执](../agent/p86-evidence/wsl-mounted-attempt.json) · [当前 HTTP 回执](../agent/p87-evidence/wsl-mounted-http.json)

发布预检仍包含 126 道公开开发题。新实现已写入证据快照指纹，旧版本登记的检查点按其原实现核验。当前命题资料包根据本版配置重新生成。[固定评测配置](../agent/p87-evidence/evaluation-config.json) · [独立命题资料包](../agent/p87-evidence/holdout-authoring.zip)

## 复现

在仓库根安装服务依赖，按[交付说明](../deliveries/profiler-agent/REPRODUCE.md)准备证据。在 WSL 中把 `--root` 指向 Windows 挂载路径即可重复跨盘对照。

```bash
python agent/p87-evidence/probe.py --root tmp/release-data --output snapshot-reader.json --pairs 3
python agent/p86-evidence/probe.py --root tmp/release-data --output lane-queue.json --expect parallel
```

[文件及哈希](../agent/p87-evidence/artifact-manifest.json)
