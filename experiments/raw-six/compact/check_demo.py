"""Optional local playback and layout checks. Requires Playwright and Chromium."""
from pathlib import Path
import shutil
import sys
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=shutil.which('chromium'), headless=True)
    errors = []
    for width, height in [(1120, 960), (375, 850)]:
        page = browser.new_page(viewport=dict(width=width,height=height), offline=True)
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.set_content(Path(__file__).with_name('demo.html').read_text())
        assert not errors, errors
        if len(sys.argv) > 1:
            page.screenshot(path=str(Path(sys.argv[1]) / f'preview{width}.png'))
        cards = page.locator('#list button')
        assert cards.count() == 7
        for j, amounts in enumerate([[11859220,12,256,592,28,21,442368],
                                     [1414402,1,4,108,3,1,4]]):
            page.locator('nav button').nth(j).click()
            for i, amount in enumerate(amounts):
                btn = cards.nth(i)
                btn.click()
                assert btn.locator('span').nth(2).inner_text() == f'{amount:,}'
                assert page.locator('#name').inner_text() == btn.locator('b').inner_text()
                assert page.locator('tbody .win').count() == 1
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        for movie in page.locator('video').all():
            movie.evaluate('(v) => v.play()')
            page.wait_for_function('Array.from(document.querySelectorAll("video")).some(v=>!v.paused && v.currentTime>0.05)', timeout=5000)
            assert abs(movie.evaluate('v=>v.duration')-8) < .01
            movie.evaluate('v=>v.pause()')
        page.close()
    assert not errors, errors
    browser.close()
    print('Offline: both layouts, 7 task tabs, 2 count options, both silent clips OK.')
