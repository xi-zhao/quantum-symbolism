"""Optional offline interaction and prediction checks. Execute from a temporary folder."""
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
base=Path(__file__).resolve().parent
ref=np.load(base/'results/predictions.npz')
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
    t=b.new_page(viewport=dict(width=1120,height=1050))
    errors=[]
    t.on('pageerror',lambda e:errors.append(str(e)))
    t.set_content((base/'demo.html').read_text())
    t.wait_for_function('window.ready===true',timeout=10000)
    t.screenshot(path='view.png')
    assert t.inner_text('#accuracy')=='95.01%'
    t.set_viewport_size(dict(width=390,height=844))
    assert t.evaluate('document.body.scrollWidth')<=390
    t.screenshot(path='phone.png',full_page=True)
    t.locator('#budget').fill('109')
    t.wait_for_function("key==='scan109'")
    t.click('#wrong')
    assert t.evaluate('labels[idx]!==winning(ps)')
    t.click('[data-k=scan110]')
    t.wait_for_function("key==='scan110'")
    t.fill('#number','1');t.click('#go')
    t.locator('#step').fill('3')
    assert t.evaluate('cls')==7
    with t.expect_download() as down:t.click('#qasm')
    down.value.save_as('download.qasm')
    assert len(Path('download.qasm').read_text().splitlines())==115
    for key in ['scan110','scan122','pair97','scan784','scan400']:
        t.click('[data-k='+key+']')
        t.wait_for_function("key==='"+key+"'")
        preds=t.evaluate("()=>Array.from({length:10000},(_,i)=>winning(infer(key,i)))")
        np.testing.assert_array_equal(preds,ref[key])
        print(key,'all 10,000 predictions agree',flush=True)
    assert not errors,errors
    b.close()
