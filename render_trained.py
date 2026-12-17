"""Render the actual API outputs in offline Chromium and save an audit sheet."""
from pathlib import Path
import json, re, sys
import xml.etree.ElementTree as ET
from playwright.sync_api import sync_playwright

root=Path(__file__).resolve().parent/'verification'
rows=json.load(sys.stdin)
for row in rows:
    svg=row['svg']
    elem=ET.fromstring(svg)
    assert elem.tag=='{http://www.w3.org/2000/svg}svg'
    assert len(elem.findall('.//{http://www.w3.org/2000/svg}path'))==svg.count('<path ')
    assert set(re.findall(r'url\(#(g\d+)\)',svg))==set(re.findall(r'id="(g\d+)"',svg))
    assert all(node.tag.split('}')[-1] in {'svg','defs','linearGradient','stop','rect','ellipse',
               'circle','polygon','line','path','polyline'} for node in elem.iter())
    assert svg==(root/row['file']).read_text()
print('XML',len(rows),'/',len(rows))
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--disable-background-networking'])
    page=browser.new_page(offline=True,viewport={'width':1320,'height':900})
    errors=[]
    page.on('console',lambda msg: errors.append(msg.text) if msg.type=='error' else None)
    page.set_content('''<style>
        *{box-sizing:border-box}
        body{background:#e9ecf1;margin:0;padding:18px;display:grid;grid-template-columns:repeat(3,1fr);grid-auto-rows:max-content;
             font:16px/1.32 Arial;color:#132338;gap:14px}
        article{background:white;border:1px solid #dce1e5;border-radius:10px;overflow:hidden}
        header{padding:12px 14px 0;min-height:98px}
        strong{color:#0a7068;margin-right:6px}
        footer{padding:10px 14px;background:#f4f7fa;font:14px/1.2 Consolas,monospace}
        canvas{display:block;width:100%;height:254px;object-fit:contain}
    </style>''')
    audit=page.evaluate("""async rows=>{
      const report=[];
      for(const row of rows){
        const doc=new DOMParser().parseFromString(row.svg,'image/svg+xml');
        if(doc.querySelector('parsererror')||doc.documentElement.localName!=='svg')throw Error(row.file);
        const card=document.createElement('article'),title=document.createElement('header');
        const label=document.createElement('strong');
        label.textContent=row.file.slice(0,2);
        title.append(label,row.prompt);
        const canvas=document.createElement('canvas');
        canvas.width=720;canvas.height=440;
        const img=new Image(720,440);
        img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(row.svg);
        await img.decode();
        const ctx=canvas.getContext('2d');
        ctx.drawImage(img,0,0,720,440);
        const pixels=new Uint32Array(ctx.getImageData(0,0,720,440).data.buffer);
        const visible=pixels.filter(n=>(n>>>24)>0).length;
        const distinctRGBA=new Set(pixels).size;
        report.push({file:row.file,visible,distinctRGBA,xml:true,rendered:visible>0&&distinctRGBA>1});
        const footer=document.createElement('footer');
        footer.textContent=row.shapes+' shapes  /  '+row.palette.length+' paints  /  '+row.tokensGenerated+' tokens  /  '+Math.round(row.wallMs)+' ms';
        card.append(title,canvas,footer);document.body.append(card);
      }
      return report;
    }""",rows)
    page.screenshot(path=str(root/'preview.png'),full_page=True)
    print('Chromium',browser.version,'nonempty non-solid renders',sum(r['rendered'] for r in audit),'/',len(rows))
    (root/'render.json').write_text(json.dumps(dict(version=browser.version,rows=audit,errors=errors),indent=2))
    browser.close()
    assert not errors,errors
    assert all(r['rendered'] for r in audit),[r for r in audit if not r['rendered']]
