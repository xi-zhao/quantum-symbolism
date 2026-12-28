"""Post-selection checks on fresh scenes/seeds and shot variance on the same clip."""
from multiprocessing import Pool
import numpy as np
from paths import MODELS, RESULTS, archive, save_json
import robot, bots, fingers, reach, wire, movie


def controls(task, pool):
    dog = task == 'go2'
    count, steps = (20, 800) if dog else (10, 10000)
    seeds = list(range(91000, 91000 + count))
    params = archive(task)['params']
    ref = np.asarray([
        v[0] for v in pool.starmap(robot.simulate, [(task, params, steps, i) for i in seeds])])
    groups = {'original': ref[:, :3] if dog else
              np.c_[ref[:, :2], np.linalg.norm(ref[:, 2:5], axis=1)]}
    if dog:
        for spec in ('133'*4, '133133233233'):
            groups[spec] = np.array(pool.map(bots.go2, [(spec, params, i) for i in seeds]))
    else:
        p = np.load(MODELS/'fingers1.npy')
        groups['fingers1'] = np.array(pool.map(fingers.run, [(p, 1, steps, i) for i in seeds]))
    result = {'seeds': seeds}
    for name, v in groups.items():
        row = dict(success=int((v[:, 0] == steps).sum()))
        if dog:
            row.update(distance=v[:, 1].mean(), lateral=abs(v[:, 2]).mean())
        else:
            row.update(path=v[:, 1].mean(), integrated=v[:, 2].mean())
        print(task, name, row, flush=True)
        row['values'] = v.tolist()
        result[name] = row
    return result


def tabletop():
    rng = np.random.default_rng(91000)
    used = set(map(tuple, np.vstack([reach.train_data()[1], reach.test_data()[1]])))
    images, labels = [], []
    for _ in range(100000):
        x, y = reach.scene(rng)
        if tuple(y) not in used:
            used.add(tuple(y))
            images.append(x)
            labels.append(y)
        if len(labels) == 1000:
            break
    assert len(labels) == 1000
    x = reach.raw(np.asarray(images))
    def correct(g):
        return int((wire.predict(g, x).reshape(-1, 64).argmax(1) == np.ravel(labels)).sum())
    result = dict(seed=91000, total=3000, original=correct(archive('reach')['gates']),
                  reach4=correct(np.load(MODELS/'reach4.npy')))
    print('VLA', result, flush=True)
    return result


def video():
    g = np.load(MODELS/'phasevideo4.npy')
    p = np.stack(list(movie.odd_frames(movie.frames(0), g)))
    mse = ((p - movie.frames(1))**2).mean(axis=(1, 2, 3))
    with np.load(RESULTS/'sideband.npz') as results:
        np.testing.assert_allclose(mse, results['phasevideo4'], rtol=0, atol=1e-13)
    variance = np.mean(p*(1-p))
    result = dict(mse=mse.mean(), variance=variance,
                  psnr_at_expected_mse_1000=-10*np.log10(mse.mean() + variance/1000))
    print('Video', result, flush=True)
    return result


if __name__ == '__main__':
    with Pool(2) as workers:
        out = {name: controls(name, workers) for name in ('go2', 'revo3')}
    out.update(reach=tabletop(), movie=video())
    save_json('replicate', out)
