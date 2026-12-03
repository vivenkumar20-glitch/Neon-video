"""Generate optional Indian English voiceovers; no visual generation service used."""
import asyncio
import json
from pathlib import Path
import edge_tts
OUT=Path("audio")
OUT.mkdir(exist_ok=True)
limit=asyncio.Semaphore(4)
async def one(i,scene):
    async with limit:
        dst=OUT/f"{i:02}.mp3"
        if dst.exists() and dst.stat().st_size>1000:
            return
        for attempt in range(3):
            try:
                await edge_tts.Communicate(scene["voice"],"en-IN-PrabhatNeural",rate="-5%",pitch="-4Hz").save(dst)
                print(dst,flush=True)
                return
            except Exception:
                if attempt==2: raise
                await asyncio.sleep(attempt+1)
async def main():
    await asyncio.gather(*(one(i,s) for i,s in enumerate(json.loads(Path('story.json').read_text()))))
asyncio.run(main())
