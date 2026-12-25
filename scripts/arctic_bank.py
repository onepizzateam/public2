"""Cache a shared-script panel from the CMU Arctic mirror."""
import json
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import numpy as np
from score_retake_pilot import sha256, decode_audio, words
from retake_paper_bank import publish_json

SPEAKERS = 'aew ahw aup awb axb bdl clb eey fem gka jmk ksp ljm lnh rms rxr slp slt'.split()
IDS = dict(start=3,c=19,d=20,anchor=10,check=12)
REV = 'b88ad416e092c4dfdffc6071f4b8e2d057a160f9'


def fetch(root,s):
    url = f'https://datasets-server.huggingface.co/rows?dataset=MikhailT%2Fcmu-arctic&config=default&split={s}&offset=0&length=25'
    rows = json.loads(subprocess.check_output(['curl','-fsSL','--retry','3',url]))['rows']
    items = {}
    for role,num in IDS.items():
        name = f'{s}-a{num:04d}.wav'
        row = next(r['row'] for r in rows if r['row']['file']==name)
        src = row['audio'][0]['src']
        if not src.startswith('https://datasets-server.huggingface.co/') or REV not in src:
            raise ValueError('Unexpected data revision')
        dest = root/name
        if not dest.exists():
            raw = dest.with_suffix('.raw')
            subprocess.run(['curl','-fsSL','--retry','3',src,'-o',str(raw)],check=True)
            x = decode_audio(raw)
            with wave.open(str(dest),'wb') as out:
                out.setparams((1,2,16000,0,'NONE','not compressed'))
                out.writeframes(np.clip(np.rint(x*32768),-32768,32767).astype('<i2').tobytes())
            raw.unlink()
        with wave.open(str(dest)) as f:
            seconds = f.getnframes()/f.getframerate()
        items[role]=dict(text=row['text'],seconds=seconds,sha256=sha256(dest),file=name)
    print(s,flush=True)
    return items


def collect(root):
    root.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        tasks = {s:pool.submit(fetch,root,s) for s in SPEAKERS}
        speakers = {}
        for s,t in tasks.items():
            try:
                speakers[s]=t.result()
            except Exception as e:
                print(s,type(e).__name__,flush=True)
    if len(speakers)!=len(SPEAKERS):
        raise ValueError('Incomplete panel')
    for key in IDS:
        if len({words(v[key]['text']) for v in speakers.values()})!=1:
            raise ValueError(f'Mismatched texts: {key}')
    publish_json(root/'bank.json',dict(revision=REV,speakers=speakers))


if __name__=='__main__':
    collect(Path(sys.argv[1]))
