"""Render the checked-in implementation note as one A4 page, with embedded CJK font.

Requires reportlab, pypdf and pypdfium2 for generation; the PDF is standalone.
"""
import argparse
import re
from html import escape
from pathlib import Path
from urllib.parse import quote
from reportlab.lib import colors
from reportlab import rl_config
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Table,TableStyle,Spacer
from pypdf import PdfReader
import pypdfium2 as pdfium

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'reports/week02/IMPLEMENTATION.md'

def inline(text):
    def link(match):
        local=(SOURCE.parent/match.group(2)).resolve()
        target=local.relative_to(ROOT).as_posix()
        kind='tree' if local.is_dir() else 'blob'
        url='https://github.com/ClareXUse/bert-ffn-cuda-lab/'+kind+'/home/week02-fused-bias-relu/'+quote(target)
        return '<a href="'+url+'" color="#245b83">'+match.group(1)+'</a>'
    text=escape(text)
    text=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',link,text)
    return re.sub(r'`([^`]+)`',r'<font color="#245b83">\1</font>',text)

def main():
    p=argparse.ArgumentParser();p.add_argument('--font',type=Path,default=Path('C:/Windows/Fonts/simhei.ttf'));a=p.parse_args()
    pdfmetrics.registerFont(TTFont('MentorCJK',str(a.font)))
    rl_config.invariant=1
    output=ROOT/'output/pdf/week02-implementation.pdf';output.parent.mkdir(parents=True,exist_ok=True)
    body=ParagraphStyle('body',fontName='MentorCJK',fontSize=10.5,leading=17.2,wordWrap='CJK',spaceAfter=8.2,textColor=colors.HexColor('#25364a'))
    heading=ParagraphStyle('title',parent=body,fontSize=18,leading=24,spaceAfter=5,textColor=colors.HexColor('#153149'))
    caption=ParagraphStyle('caption',parent=body,fontSize=8,leading=12,textColor=colors.HexColor('#526477'),spaceAfter=13)
    cell=ParagraphStyle('cell',parent=body,fontSize=9.5,leading=13.2,spaceAfter=0)
    header=ParagraphStyle('header',parent=cell,textColor=colors.white)
    story=[]
    for block in SOURCE.read_text(encoding='utf-8').strip().split('\n\n'):
        if block.startswith('# '):
            story.append(Paragraph(inline(block[2:]),heading))
            story.append(Paragraph('导师验收用摘要 · 2026-12-04 · 开发复核完成，待独立评审',caption))
        elif block.startswith('|'):
            rows=[line.strip('|').split('|') for line in block.splitlines()]
            rows=[rows[0],*rows[2:]]
            table=Table([[Paragraph(inline(c),header if i==0 else cell) for c in row] for i,row in enumerate(rows)],colWidths=[78,142,151,76])
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#245b83')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f0f5f8'),colors.white]),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),9),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#b7c7d2'))]))
            story.extend([table,Spacer(1,10)])
        else:story.append(Paragraph(inline(block),body))
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#b7c7d2'));canvas.line(43,33,A4[0]-43,33)
        canvas.setFont('MentorCJK',7.5);canvas.setFillColor(colors.HexColor('#526477'))
        canvas.drawString(43,21,'原始数据、复现与限制：PR #70 · 实测源码 bf306aa')
        canvas.linkURL('https://github.com/ClareXUse/bert-ffn-cuda-lab/pull/70',(43,16,370,30),relative=0)
        canvas.drawRightString(A4[0]-43,21,str(doc.page))
    doc=SimpleDocTemplate(str(output),pagesize=A4,leftMargin=43,rightMargin=43,topMargin=34,bottomMargin=43,title='第二周 Bias + ReLU 实现说明',author='ClareXUse')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    preview=ROOT/'tmp/pdfs/week02-implementation.png';preview.parent.mkdir(parents=True,exist_ok=True)
    reader=PdfReader(output)
    if len(reader.pages)!=1:raise ValueError(f'Expected one page; produced {len(reader.pages)}')
    extracted=''.join(page.extract_text() for page in reader.pages)
    for required in ('0.9','1.426','稳定收益','进程实际峰值'):
        if required not in extracted:raise ValueError('PDF text check failed: '+required)
    rendered=pdfium.PdfDocument(str(output))
    page=rendered[0];bitmap=page.render(scale=1.6)
    bitmap.to_pil().save(preview)
    bitmap.close();page.close();rendered.close()
    print('Verified one-page PDF:',output)

if __name__=='__main__':main()
