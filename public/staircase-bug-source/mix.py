"""Build the six-minute audio track: narration, original tonal cues and foyer foley."""
import json
from pathlib import Path
import subprocess as sp
import numpy as np
from math import pi
S=Path(__file__).resolve().parent
RATE=44100
OUT=S/'video'
STORY=json.loads((S/'story.json').read_text())
def midi(n):return 440*2**((n-69)/12)
def note(a,when,n,dur,vol,kind='pluck',pan=.5):
    if when<0 or when>=360:return
    ii=int(when*RATE); m=min(int(dur*RATE),len(a)-ii)
    if not m:return
    t=np.arange(m,dtype=np.float32)/RATE
    on=np.minimum(1,t*(45 if kind=='pluck' else 10))
    off=np.minimum(1,(m/RATE-t)*7)
    k=midi(n)
    if kind=='pluck':
        signal=(np.sin(t*(k*2*pi))+.32*np.sin(t*(k*4*pi))+.12*np.sin(t*(k*6.1*pi)))*np.exp(-3.7*t)
    else:
        signal=(.7*np.sin(t*(k*2*pi))+.18*np.sin(t*(k*4.01*pi))+.08*np.sin(t*(k*6*pi)))*(.8+.2*np.sin(t*2*pi*.18))
    s=signal*on*off*vol
    a[ii:ii+m,0]+=s*(1-pan*.62)
    a[ii:ii+m,1]+=s*(.38+pan*.62)
def pulse(a,when,vol,seed=0,tone=153):
    if when<0 or when>=360:return
    j=int(when*RATE); m=min(round(.14*RATE),len(a)-j)
    t=np.arange(m,dtype=np.float32)/RATE
    x=(.41*np.sin(t*(2*pi*tone))+.29*np.sin(t*(2*pi*tone*1.19))+.14*np.random.default_rng(seed).normal(size=m))*np.exp(-t*39)*np.minimum(t*270,1)*vol
    a[j:j+m,0]+=x*.83;a[j:j+m,1]+=x
def run(*a): return sp.check_output(a)
mix=np.zeros((RATE*360,2),np.float32)
chords=[(48,55,59,62),(45,52,55,60),(41,48,52,57),(43,50,57,62)]
for i in range(12):
    for j in range(5):
        a=30*i+6*j
        c=chords[(i+j)%4]
        for k,n in enumerate(c):
            note(mix,a+.09*k,n,5.85,.010 if k else .014,'pad',.14+.24*k)
            note(mix,a+.1+k*.34,n+12,1.7,.014,'pluck',.85-.23*k)
        note(mix,a+3.48,c[2]+12,1.45,.013,'pluck',.7)
    for j,t in enumerate((.15,7.25,14.5,22)):
        note(mix,30*i+t,73+(i+j)%5,.29,.022,'pluck',.62)
    if i in (0,1,4,10,11):
        for j,t in enumerate(np.arange(.6,29,.95)):
            pulse(mix,30*i+t,.023,j+i,120+(j%3)*25)
    fn=S/'audio'/f'{i:02}.mp3'
    seconds=float(run('ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(fn)))
    tempo=seconds/(28.5 if i%2==0 else 28.4)
    data=run('ffmpeg','-nostdin','-v','error','-i',str(fn),'-af',f'atempo={tempo:.5f},highpass=f=85,lowpass=f=11300,acompressor=threshold=0.11:ratio=2.0:attack=9:release=90','-ar',str(RATE),'-ac','1','-f','f32le','-')
    samples=np.frombuffer(data,dtype=np.float32).copy()[:int(RATE*28.7)]
    rms=float(np.sqrt(np.mean(samples*samples)))
    samples*=min(3.2,.102/max(.005,rms))
    # Duck on real narration energy with a centered moving envelope.
    i0=int((i*30+.52)*RATE); dst=mix[i0:i0+len(samples)]
    chunk=max(1,RATE//25); amp=np.array([np.sqrt(np.mean(samples[j:j+chunk]**2)) for j in range(0,len(samples),chunk)])
    duck=np.interp(np.arange(len(samples)),np.arange(len(amp))*chunk,.42+.58*(1-np.minimum(amp/.09,1)))
    dst*=duck[:,None]
    dst[:,0]+=samples*.92; dst[:,1]+=samples*.92
    print(f'{i+1:02}: voice {len(samples)/RATE:.2f}s',flush=True)
mix[:RATE//2]*=np.linspace(0,1,RATE//2)[:,None]
mix[-RATE//2:]*=np.linspace(1,0,RATE//2)[:,None]
enc=sp.Popen(['ffmpeg','-nostdin','-v','error','-y','-f','f32le','-ar',str(RATE),'-ac','2','-i','-','-af','alimiter=limit=0.92:level=false','-c:a','aac','-b:a','112k',str(OUT/'mix.m4a')],stdin=sp.PIPE)
enc.communicate(mix.tobytes())
if enc.returncode:raise SystemExit(enc.returncode)
