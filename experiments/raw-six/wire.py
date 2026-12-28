"""Single-qubit raw-address gates and derivative-free, finite candidate search."""
import numpy as np


def step(v, axis, angle):
    i = int(axis)
    j, k = (i+1) % 3, (i+2) % 3
    c, s = np.cos(angle), np.sin(angle)
    out = np.empty_like(v)
    out[i] = v[i]
    out[j] = c*v[j] - s*v[k]
    out[k] = s*v[j] + c*v[k]
    return out


def angle(gate, x):
    _, index, slope, bias = gate
    return slope*x[int(index)] + bias if slope else bias


def initial(n):
    v = np.zeros((3,n))
    v[2] = 1
    return v


def predict(gates, x):
    v = initial(x.shape[1])
    for g in gates:
        v = step(v, g[0], angle(g,x))
    return .5 - .5*v[2]


def sweep(gates, x, loss, delta, rng, rewire=True):
    """Cache unchanged suffixes. Every proposal is scored on the complete wire."""
    prefix = initial(x.shape[1])
    suffix = [prefix]
    for g in gates[:0:-1]:
        suffix.append(step(suffix[-1], g[0], -angle(g,x)))
    for g in gates:
        tail = suffix.pop()
        choices = [g.copy()]
        for j in (2,3):
            for sign in (1,-1):
                trial = g.copy()
                trial[j] += sign * delta
                choices.append(trial)
        if rewire:
            for a, i in [(rng.integers(3),g[1]), (g[0],rng.integers(len(x)))]:
                choices.append(np.array([a,i,g[2],g[3]]))
            choices.append(np.zeros(4))
        best = np.inf
        for trial in choices:
            v = step(prefix, trial[0], angle(trial,x))
            z = v[0]*tail[0] + v[1]*tail[1] + v[2]*tail[2]
            score = loss(.5 - .5*z)
            if score < best:
                best, next_state = score, v
                g[:] = trial
        prefix = next_state
    return best


def check_gate_table(gates, width):
    assert gates.ndim == 2 and gates.shape[1] == 4 and np.isfinite(gates).all()
    assert (gates[:,:2].astype(int) == gates[:,:2]).all()
    assert (gates[:,:2] >= 0).all() and (gates[:,:2] < [3,width]).all()


def simplify(gates):
    return gates[(gates[:,2:] != 0).any(axis=1)]
