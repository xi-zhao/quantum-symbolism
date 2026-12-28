"""Render the budget ledger and offline report from the archived score tables."""
import base64
import csv
import json
from pathlib import Path
import sys
from paths import HERE, RESULTS, record


def read(name):
    return json.loads((RESULTS / (name + '.json')).read_text())


def ledger():
    speech, text, rgb, world, dog, hand, video = [
        record(k) for k in ('voice', 'text', 'reach', 'world', 'go2', 'revo3', 'movie')]
    dog, hand = dog['trained'], hand['trained']
    channels = 3 * video['pixels_per_frame']
    tasks = [
        ('voice', 'clip', speech['total_gates'], max(speech['gates']), 'correct', speech['correct'], ['voice']),
        ('text', 'character_draw', 108, 9, 'ppl', text['all'], ['character']),
        ('reach', 'command', 64*rgb['gates'], rgb['gates'], 'correct', rgb['correct'], ['reach']),
        ('world', '12_actions', world['total_gates'], 2*max(world['encoder_gates'])+12,
         'correct', world['correct'], ['world']),
        ('go2', 'step', 96, 8, 'distance', dog['distance'], ['go2', 'legs']),
        ('revo3', 'step', 168, 8, 'integrated', hand['integrated'], ['revo3', 'fingers']),
        ('movie', 'frame', channels*video['gates'], video['gates'], 'psnr', video['circuit'],
         ['movie', 'symmetric', 'offset', 'sideband', 'boundary']),
    ]
    rows = []
    for task, unit, total, depth, metric, target, groups in tasks:
        options = []
        for group in groups:
            data = read(group)
            for v in data if isinstance(data, list) else [data]:
                passes = v[metric] <= target if metric == 'ppl' else v[metric] >= target
                if task == 'go2':
                    passes &= v['success'] == dog['episodes']
                if task == 'revo3':
                    passes &= v['success'] == hand['episodes'] and v['path'] >= hand['path']
                assert v.get('passed', passes) == passes
                tag = v.get('tag') or v.get('name') or v.get('spec') or v.get('tol') or v['max_gates']
                options.append(dict(task=task, unit=unit, source=group, variant=str(tag),
                                    baseline_total=total, baseline_max=depth,
                                    total=v['total'], max_gates=v['max_gates'],
                                    metric=metric, baseline=target, measured=v[metric],
                                    success=v.get('success'), lateral=v.get('lateral'), path=v.get('path'),
                                    sampled_accuracy=v.get('shots', {}).get('mean') if task != 'world'
                                    else sum(v['sampled_correct']) / (len(v['sampled_correct'])*world['total']),
                                    passed=passes, shortest=False))
        options.sort(key=lambda r: r['total'])
        first = next(r for r in options if r['passed'])
        first['shortest'] = True
        rows.extend(options)
    return rows


def render(folder):
    rows = ledger()
    with (folder / 'budgets.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    html = (HERE / 'screen.html').read_text().replace('/*DATA*/', json.dumps(rows))
    for name in ['go2', 'revo3']:
        encoded = base64.b64encode((HERE / (name + '.mp4')).read_bytes()).decode()
        html = html.replace('@@' + name, encoded)
    (folder / 'demo.html').write_text(html)
    print(len(rows), 'candidate results')
    for v in rows:
        if v['shortest']:
            print(v['task'], v['baseline_total'], v['total'], v['measured'],
                  f"{v['baseline_total']/v['total']:.3f}x", f"{100*(1-v['total']/v['baseline_total']):.3f}%")


if __name__ == '__main__':
    render(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
