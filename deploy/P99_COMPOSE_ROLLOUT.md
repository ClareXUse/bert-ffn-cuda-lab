# Compose 单实例镜像切换与回滚

使用当前运行实例的 Compose 文件和环境变量，并事先在本地准备候选镜像。命令比对当前配置指纹，固定当前与候选的镜像 ID。旧服务排空后，候选镜像在同一任务卷上运行只读预检。替换时接纳保持关闭，候选镜像健康且共享任务卷和证据挂载核对成功后，恢复原有接纳状态。加 `--check-model` 可要求候选在重新接纳前通过模型就绪检查。

```bash
python -m deploy.compose_rollout --env-file deploy/.env \
  --candidate-image profiler-candidate:verified \
  --image-file tmp/profiler-active.json
```

`--image-file` 由工具维护，父目录须已存在。后续执行 Compose 命令时，最后加载这个文件以沿用当前镜像。

```bash
docker compose --env-file deploy/.env -f deploy/compose.yaml -f tmp/profiler-active.json ps
```

候选预检出错时，原容器继续运行并恢复原有接纳状态。候选启动失败时，工具使用同一 Compose 配置启动已固定的上一个镜像，通过健康和挂载检查后再恢复接纳。两种已恢复的失败均返回退出码 3。命令被中断，或无法确认回滚及重开结果时，同目录的 `.lock` 会保留。先核对运行中的镜像和任务接纳状态，再处理该锁。[Docker Compose 的镜像启动选项](https://docs.docker.com/reference/cli/docker/compose/up/)

Linux Compose CI 在模型替身持有一个已有任务时触发升级，先确认新登记收到 503，再释放任务并切换到健康镜像。第二次换入预检可通过而启动失败的镜像，验证自动恢复上一镜像，原账户仍能读取相同任务结果和 SSE 事件。CI 的两个测试镜像从隔离容器生成，共享卷内容留在原卷。[容器镜像提交规则](https://docs.docker.com/reference/cli/docker/container/commit/)
