"""Read-only visual comparison: actual parent/child front RGB at the original 15 Hz."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

p=argparse.ArgumentParser()
for k in ('parent','child','output'): p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args()
def sha(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(x):return json.loads((x/'manifest.json').read_text())
m,c=load(a.parent),load(a.child); assert m['success_original'] is False and c['success_original'] is True and c['parent_manifest_sha256']==sha(a.parent/'manifest.json')
n=m['executed_actions']; cut=c['prefix_actions']; end=c['executed_actions']
def dec(x):
    src=next((x/'dataset/videos/observation.images.front').rglob('*.mp4'))
    v=av.open(str(src)); v.streams.video[0].thread_count=1
    return v,iter(v.decode(video=0))
parent,pframes=dec(a.parent); child,kframes=dec(a.child)
with np.load(a.child/'terminal_observation.npz',allow_pickle=False) as z:term=Image.fromarray(z['front']).resize((480,360))
assert not a.output.exists(); tmp=a.output.with_suffix('.pending.mp4')
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
out=av.open(str(tmp),'w'); stream=out.add_stream('libx264',rate=15); stream.width=960;stream.height=392;stream.pix_fmt='yuv420p';stream.thread_count=1;stream.options={'crf':'25','preset':'veryfast'}
for t in range(n):
    l=next(pframes).to_image().resize((480,360))
    r=next(kframes).to_image().resize((480,360)) if t<end else term
    room=Image.new('RGB',(960,392),(23,28,34)); room.paste(l,(0,32)); room.paste(r,(480,32))
    canvas=ImageDraw.Draw(room)
    canvas.text((8,6),f'R3 autonomous  |  timeout at {n} actions',font=font,fill=(255,235,223))
    helper=(f'Same start  |  original actions 0-{cut-1}' if t<cut else (f'Scripted correction  |  action {t}' if t<end else f'Success at {end}  |  terminal observation held'))
    canvas.text((488,6),helper,font=font,fill=(186,241,217))
    for pkt in stream.encode(av.VideoFrame.from_image(room)): out.mux(pkt)
for pkt in stream.encode():out.mux(pkt)
out.close(); parent.close();child.close()
with av.open(str(tmp)) as check:
    video=check.streams.video[0]; assert (video.width,video.height,video.average_rate)==(960,392,15)
    assert sum(1 for _ in check.decode(video=0))==n
tmp.rename(a.output)
print('PAIRED_REPLAY_VIDEO',a.output,n,'frames',sha(a.output))
