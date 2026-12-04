# 绑定候选提交的离线审查包

新版审查包纳入了多会话事件流和双实例模型隔离的原始回执。审查者可在离线核验中重放 36 次事件流连接申请、2 条断线后补读的任务事件和 4 个完成的模型替身任务。评测口径仍绑定原有 126 道公开开发题。[运行及核验入口](REPRODUCE.md#离线核验发布工件)

此前实际下载的第三版工件中，两项运行记录由 CI 单独上传，离线 ZIP 未纳入这两项。该包记录了 GitHub 为 PR 构造的合并提交。现在发布预览从 PR 候选提交出包，另行运行的 Windows、Linux 和 Compose 检查保留合并视图。核验端可从发布记录获取候选提交与压缩包 SHA-256，再分别检查。[上一轮工件核对](p89-evidence/previous-ci-packet.json) · [GitHub PR 工作流提交规则](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#how-the-merge-branch-affects-your-workflow)

| 新增离线核验 | 核验内容 |
| --- | --- |
| 多会话 SSE | 重算各会话接入和拒绝数，核对 HTTP 429/503 及重试时间，比较断线前后的原始事件和游标 |
| 双实例模型替身 | 复放任务结果、登记 Trace 和生成调用，核对另一实例完成时的运行区间、错误模型 digest 拒绝及恢复后的工具回执复用 |
| 候选提交 | 使用单独取得的提交号和压缩包摘要核对归档 |

演练禁止网络连接和启动子进程。四份改动后的归档在重新计算成员哈希后，仍被拒绝，覆盖重试提示、续读游标、实例先后关系和检查点复用。额外测试了错误的候选提交号。当前核验器仍可校验匹配固定配置的第三版包。[演练程序](p89-evidence/rehearse.py)

独立留出题和人工盲评仍分开验收。包里的双实例任务使用回环模型替身。[文件指纹](p89-evidence/artifact-manifest.json)
