"""Run inside a temporary directory. Requires Chromium and Playwright."""
from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
 t=b.new_page(viewport={'width':390,'height':844})
 errors=[]
 t.on('pageerror',lambda e:errors.append(str(e)))
 t.set_content((Path(__file__).resolve().parent/'demo.html').read_text())
 t.wait_for_function('window.ready===true',timeout=10000)
 assert t.evaluate('document.body.scrollWidth')==390
 t.screenshot(path='phone.png')
 t.click('#startw');assert t.evaluate('epoch')==0
 print('start',t.inner_text('#progress'),t.evaluate('chosen'))
 t.locator('#epoch').fill('4');assert t.evaluate('epoch')==4
 t.click('#endw');assert t.evaluate('epoch')==15
 print('end',t.inner_text('#progress'),t.evaluate('chosen'))
 t.click('#wrong');print(t.inner_text('#status'),t.evaluate('chosen'))
 t.click('#prev');t.click('#next');t.select_option('#variant','grid');t.click('#all')
 t.click('#play');t.wait_for_timeout(400);t.click('#play');assert 0<t.evaluate('pos')<2808
 t.click('#draw');r=t.locator('#pad').bounding_box()
 def pt(u,v):return (r['x']+r['width']*u,r['y']+r['height']*v)
 t.mouse.move(*pt(.23,.17));t.mouse.down();t.mouse.move(*pt(.76,.17),steps=15);t.mouse.move(*pt(.4,.85),steps=20);t.mouse.up()
 print('drawing',t.evaluate('chosen'),flush=True)
 t.click('#draw')
 t.select_option('#variant','bin')
 t.fill('#number','1');t.click('#go')
 with t.expect_download() as d:t.click('#qasm')
 d.value.save_as('download.qasm')
 print('download',d.value.suggested_filename,len(Path('download.qasm').read_text().splitlines()),flush=True)
 for name in ('grid','gridaug','bin','binaug'):
  t.select_option('#variant',name)
  total=0;delta=0
  for n in range(0,10000,1000):
   q=t.evaluate("""(start)=>{let correct=0,err=0;for(let i=start;i<start+1000;i++){let p=run(model,raw.subarray(784*i,784*(i+1)),false).best;correct+=p===labels[i]?1:0;err+=p!==model.pred[i]?1:0}return [correct,err]}""",n)
   total+=q[0];delta+=q[1]
  print(name,total,'mismatches',delta,flush=True)
  assert delta==0 and total==t.evaluate('model.correct')
 assert not errors,errors
 b.close()
