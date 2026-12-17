"""Optional end-to-end validity evaluation. Requires requests.
Only the evaluation driver downloads captions. Node inference stays offline.
"""
from pathlib import Path
import hashlib, json, subprocess, time
import xml.etree.ElementTree as ET
import requests
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent
manifest=json.loads((root/'artifacts/metrics.json').read_text())
limit=json.loads((root/'artifacts/vocab.json').read_text()).get('L') if manifest['paramCount']==50538240 else 256
start=time.perf_counter()
def fetch(offset):
    url='https://datasets-server.huggingface.co/rows'
    params=dict(dataset='wexhi/text-to-svg',config='default',split='train',offset=offset,length=min(100,740161-offset))
    for trial in range(6):
        try:
            r=requests.get(url,params=params,timeout=40)
            r.raise_for_status()
            rows=r.json()['rows']
            assert [x['row_idx'] for x in rows]==list(range(offset,offset+params['length']))
            return [x['row']['caption'] for x in rows]
        except Exception as exc:
            if trial==5: raise
            print('retry',offset,type(exc).__name__,flush=True)
            time.sleep(2**trial)
with ThreadPoolExecutor(4) as pool:
    captions=[s for batch in pool.map(fetch,range(735000,740161,100)) for s in batch]
assert len(captions)==5161
print('held-out captions',len(captions),flush=True)
code="""
import {createSvgGenerator} from './infer.mjs';
const gen=await createSvgGenerator();
let s='';
process.stdin.setEncoding('utf8');
for await (const chunk of process.stdin) s+=chunk;
for (const prompt of JSON.parse(s)) {
  const result=await gen.generate(prompt);
  console.log(JSON.stringify(result));
}
"""
def evaluate(part):
    child=subprocess.Popen(['node','--input-type=module','-e',code],cwd=root,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8')
    child.stdin.write(json.dumps(part))
    child.stdin.close()
    valid=nonempty=total=capped=0
    for row in child.stdout:
        item=json.loads(row)
        total+=1
        if item['tokensGenerated']==limit: capped+=1
        try:
            elem=ET.fromstring(item['svg'])
            if elem.tag=='{http://www.w3.org/2000/svg}svg':
                valid+=1
                nonempty+=int(len(elem)>0)
        except ET.ParseError: pass
        if total%400==0: print(child.pid,total,valid,nonempty,round(time.perf_counter()-start,2),flush=True)
    assert child.wait()==0 and total==len(part)
    return total,valid,nonempty,capped
with ThreadPoolExecutor(3) as pool:
    parts=list(pool.map(evaluate,[captions[i::3] for i in range(3)]))
total,valid,nonempty,capped=map(sum,zip(*parts))
metrics=dict(split=[735000,740161],rows=total,validXml=valid,nonempty=nonempty,hitLimit=capped,
    validSvgRate=valid/total,weightSHA256=hashlib.sha256((root/'artifacts/weights.fp16.bin').read_bytes()).hexdigest())
print(metrics,flush=True)
(root/'artifacts/local-validation.json').write_text(json.dumps(metrics,indent=2))
