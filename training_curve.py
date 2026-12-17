"""Turn the actual Kaggle metrics into a complete, time-ordered curve."""
from pathlib import Path
import csv, json
root=Path(__file__).resolve().parent
m=json.loads((root/'artifacts/metrics.json').read_text())
assert m['paramCount']==50538240 and not m['synthetic']
assert m['validationStart']==735000 and m['validationRows']==5161
rows={}
for step,seconds,loss,tokens in m['curve']:
    rows[step]=dict(steps=step,trainMinutes=seconds/60,tokens=tokens,meanTrainLoss=loss)
for step,seconds,tokens,loss,rate,size in m['validationCurve']:
    row=rows.setdefault(step,dict(steps=step,trainMinutes=seconds/60,tokens=tokens))
    row.update(valLoss=loss,validSvgRate=rate,validationRows=size)
last=rows[max(rows)]
assert last['steps']==m['steps'] and last['tokens']==m['trainedTokens']
assert last['valLoss']==m['valLoss'] and last['validSvgRate']==m['validSvgRate']
out=root/'verification'
out.mkdir(exist_ok=True)
with (out/'training-curve.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames='steps trainMinutes tokens meanTrainLoss valLoss validSvgRate validationRows'.split())
    writer.writeheader()
    for step in sorted(rows): writer.writerow(rows[step])
print(json.dumps({k:v for k,v in m.items() if k not in ('curve','layout')},indent=2))
print('Curve points',len(rows))
