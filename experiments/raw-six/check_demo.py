"""Optional test of the local HTML without network access, using Playwright and Chromium."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import shutil
import sys

page_file = Path(__file__).resolve().with_name('demo.html')
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=shutil.which('chromium'), headless=True)
    t = browser.new_page(viewport={'width':1120,'height':930},offline=True)
    errors = []
    t.on('pageerror',lambda e:errors.append(str(e)))
    t.set_content(page_file.read_text(encoding='utf-8'))
    assert not errors, errors
    if len(sys.argv)>1:
        t.screenshot(path=sys.argv[1])
    tabs = t.locator('nav button')
    for _ in range(20):
        for i in range(3):
            t.locator('#ct button').nth(i).evaluate('(e)=>e.click()')
            assert '命中' in t.locator('#pos').inner_text() and '未命中' not in t.locator('#pos').inner_text()
        t.locator('#more').evaluate('(e)=>e.click()')
    tabs.nth(1).click()
    for _ in range(30):
        t.locator('#step').fill('12')
        assert '未命中' not in t.locator('#pos').inner_text()
        t.locator('#more').evaluate('(e)=>e.click()')
    t.locator('#step').fill('4')
    assert '第 4 步' in t.locator('#pos').inner_text()
    tabs.nth(2).click()
    for i in range(10):
        t.locator('#words button').nth(i).click()
        t.wait_for_function('document.querySelector("audio").readyState>=2', timeout=5000)
    tabs.nth(3).click()
    for i in range(4):
        t.locator('#choices button').nth(i).click()
        assert len(t.locator('#lines div').all())==3
    def playback(seconds):
        t.wait_for_function('document.querySelector("video").readyState>=2', timeout=5000)
        t.locator('video').evaluate('(v)=>v.play()')
        t.wait_for_function('document.querySelector("video").currentTime>.06',timeout=5000)
        assert abs(t.locator('video').evaluate('(v)=>v.duration')-seconds)<.01
    tabs.nth(4).click()
    playback(8)
    t.locator('#hand').click()
    playback(20)
    tabs.nth(5).click()
    playback(4)
    t.set_viewport_size(dict(width=375,height=810))
    for i in range(6):
        tabs.nth(i).click()
        assert t.evaluate('document.body.scrollWidth<=window.innerWidth'),i
    assert not errors,errors
    browser.close()
    print('60 commands, 30 rollouts, 10 WAVs, 4 prompts, 3 videos, 6 mobile panels OK')
