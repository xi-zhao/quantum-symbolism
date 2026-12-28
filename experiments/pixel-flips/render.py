"""Optional offline rendering of the interactive demo (Playwright & chromium)."""
from pathlib import Path
import base64,subprocess,sys
from playwright.sync_api import sync_playwright
root=Path(__file__).parent
target=Path(sys.argv[1]);target.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
    tab=browser.new_page(viewport={'width':1150,'height':860})
    tab.on('pageerror',lambda e:print('ERROR',e,flush=True))
    tab.set_content((root/'demo.html').read_text())
    tab.wait_for_function('window.ready===true',timeout=10000)
    tab.screenshot(path=str(target/'desktop.png'))
    def frame(i):return base64.b64decode(tab.evaluate('i=>frameFilm(i)',i))
    (target/'cover.png').write_bytes(frame(0))
    (target/'part.png').write_bytes(frame(34))
    if len(sys.argv)==2:
        proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','image2pipe','-c:v','png','-framerate','30','-i','-','-c:v','libx264','-threads','2','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(target/'pixels.mp4')],stdin=subprocess.PIPE)
        for i in range(450):proc.stdin.write(frame(i))
        proc.stdin.close();assert proc.wait()==0
    browser.close()
