"""Optional offline Chromium raster check. Called by verify_local.mjs --render."""
import json
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

items=json.load(sys.stdin)
with sync_playwright() as p:
    b=p.chromium.launch(headless=True, args=['--disable-background-networking'])
    page=b.new_page(offline=True,viewport={'width':1000,'height':340*((len(items)+1)//2)})
    page.set_content("""
    <style>
    body { margin:0; display:grid; grid-template-columns:500px 500px; background:#eee; }
    section { width:500px; height:340px; background:white; }
    header { height:40px; box-sizing:border-box; font:18px Arial; padding:10px 14px; color:#f6f7f9; background:#192030; }
    canvas { width:500px; height:300px; }
    </style>
    """)
    errors=[]
    page.on("console",lambda msg: errors.append(msg.text) if msg.type=='error' else None)
    report=page.evaluate("""async items => {
        const info=[];
        for(const {prompt,svg} of items){
            const root=new DOMParser().parseFromString(svg, 'image/svg+xml').documentElement;
            if(root.localName!='svg'||root.querySelector('parsererror')||!root.childElementCount)
                throw Error('Invalid XML: '+prompt);
            const panel=document.createElement('section');
            const h=document.createElement('header');
            h.textContent=prompt;
            const canvas=document.createElement('canvas');
            canvas.width=500; canvas.height=300;
            panel.append(h,canvas); document.body.append(panel);
            const img=new Image(500,300);
            img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(svg);
            await img.decode();
            const ctx=canvas.getContext('2d');
            ctx.drawImage(img,0,0,500,300);
            const pixels = new Uint32Array(ctx.getImageData(0,0,500,300).data.buffer);
            const visible=pixels.filter(x=>(x>>>24)>0).length;
            const distinct=new Set(pixels).size;
            if(!visible || distinct<2) throw Error('Empty or solid image: '+prompt);
            info.push([prompt,root.childElementCount,visible,distinct]);
        }
        return info;
    }""",items)
    print('Chromium',b.version,'prompt / elements / painted pixels / distinct RGBA')
    for row in report: print(*row)
    page.screenshot(path=str(Path(__file__).resolve().parent/'stage1/preview.png'), full_page=True)
    b.close()
    assert not errors,errors

