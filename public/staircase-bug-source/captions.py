"""Create WebVTT captions aligned to the exact narrate/mix settings."""
import asyncio, edge_tts, json, subprocess, textwrap, html
from pathlib import Path
STORY=json.loads(Path('story.json').read_text())
limit=asyncio.Semaphore(4)
def clock(t):
    ms=round(t*1000)
    return f'{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d}.{ms%1000:03d}'
async def sc(i,sc):
    async with limit:
        t=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',f'audio/{i:02}.mp3']))
        speed=t/(28.5 if i%2==0 else 28.4)
        words=[]
        async for indata in edge_tts.Communicate(sc['voice'],'en-IN-PrabhatNeural',rate='-5%',pitch='-4Hz',boundary='WordBoundary').stream():
            if indata['type']=='WordBoundary':
                a,b=indata['offset']/1e7,indata['duration']/1e7
                words.append((i*30+.52+a/speed,i*30+.52+(a+b)/speed,html.unescape(indata['text'])))
        # The timed words omit punctuation; lift punctuation from the script when the spelling matches.
        import re
        orig=re.findall(r"\S+",sc['voice'])
        if len(orig)==len(words):
            words=[(a,b,actual) for (a,b,word),actual in zip(words,orig)]
        lines=[]
        group=[]
        for w in words:
            group.append(w)
            if len(' '.join(x[2] for x in group))>54 or (len(group)>4 and w[2].endswith(('.', '?', '!'))):
                lines.append(group);group=[]
        if group: lines.append(group)
        out=[]
        for j,g in enumerate(lines):
            a=g[0][0];b=g[-1][1]+.07
            if j+1<len(lines):b=min(b,lines[j+1][0][0]-.03)
            b=max(b,a+.25)
            out.append(clock(a)+' --> '+clock(b)+'\n'+textwrap.fill(' '.join(x[2] for x in g),width=37))
        return out
async def main():
    results=await asyncio.gather(*(sc(i,s) for i,s in enumerate(STORY)))
    Path('staircase-bug.vtt').write_text('WEBVTT\n\n'+'\n\n'.join(c for group in results for c in group)+'\n')
asyncio.run(main())
