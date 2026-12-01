"""Package committed report, source and experiment data; omit weights and traces."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/packages/week01-code-and-data.zip'


def main():
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    paths = ['README.md','requirements.txt','docs','scripts','tests','reports',
             'coursework/工具','coursework/输入','coursework/核对基准','output/pdf']
    archive = subprocess.check_output(['git','archive','--format=zip',commit,'--',*paths],cwd=ROOT)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    manifest = []
    with zipfile.ZipFile(io.BytesIO(archive)) as source, zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED) as target:
        for entry in source.infolist():
            if entry.is_dir():
                continue
            data = source.read(entry.filename)
            target.writestr('week01-delivery/'+entry.filename,data)
            manifest.append({'file':entry.filename,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
        info = {'source_repository':'https://github.com/ClareXUse/bert-ffn-cuda-lab',
                'source_commit':commit,'files':manifest}
        target.writestr('week01-delivery/PACKAGE_MANIFEST.json',json.dumps(info,ensure_ascii=False,indent=2)+'\n')
        target.writestr('week01-delivery/OPEN_FIRST.txt',
                        '先阅读 output/pdf/week01-report.pdf。\n'
                        '复现命令及文件说明见 reports/week01-delivery/README.md。\n'
                        '代码和数据来自 PACKAGE_MANIFEST.json 中记录的提交。\n'
                        '报告为已有结果整理，未新增 GPU 测量。\n')
    with zipfile.ZipFile(OUT) as check:
        assert check.testzip() is None
        for entry in manifest:
            data=check.read('week01-delivery/'+entry['file'])
            assert hashlib.sha256(data).hexdigest()==entry['sha256']
    print(f'{OUT.name}: {len(manifest)} files, {OUT.stat().st_size} bytes, commit {commit[:12]}')


if __name__ == '__main__':
    main()
