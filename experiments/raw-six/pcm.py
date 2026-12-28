"""Copy the official 10-word split verbatim. The only signal operation is end padding."""
import hashlib
import io
from pathlib import Path
import sys
import tarfile
import wave
import numpy as np

WORDS = "yes no up down left right on off stop go".split()


def decode(raw):
    with wave.open(io.BytesIO(raw)) as w:
        assert (w.getframerate(), w.getsampwidth(), w.getnchannels()) == (16000, 2, 1)
        pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2")
        return np.pad(pcm, (0, 16000 - len(pcm)))


def prepare(archive, out):
    with open(archive, "rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == (
            "743935421bb51cccdb6bdd152e04c5c70274e935c82119ad7faeec31780d811d")
    files, labels, chunks, split = [], [], [], {}
    with tarfile.open(archive, "r|gz") as tar:
        for m in tar:
            name = m.name.removeprefix("./")
            if name in ("validation_list.txt", "testing_list.txt"):
                for k in tar.extractfile(m).read().decode().splitlines():
                    split[k] = 1 if name == "validation_list.txt" else 2
            word = name.split("/")[0]
            if word in WORDS and name.endswith(".wav"):
                files.append(name)
                labels.append(WORDS.index(word))
                chunks.append(decode(tar.extractfile(m).read()))
    mode = np.array([split.get(k, 0) for k in files])
    speakers = [{Path(k).name.split("_nohash_")[0] for k, s in zip(files, mode)
                 if s == i} for i in range(3)]
    assert all(not (a & b) for i, a in enumerate(speakers) for b in speakers[:i])
    np.testing.assert_array_equal(np.bincount(mode), [18538, 2577, 2567])
    print("examples", np.bincount(mode), "speakers", list(map(len, speakers)))
    np.savez(out, x=np.stack(chunks), y=labels, ids=files, split=mode)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
