"""
WarpGate's column embeddings with Web Table Embeddings (its model, sec. 4.3 of the paper; ddrg/web_table_embeddings_combo64):

    python warpgate.py <lake dir> <weights.bin> <out dir>

  column   the mean vector of up to SAMPLE random non-missing values (the paper: 10 to 1,000 values work alike), scaled
           to length 1; two columns are compared by cosine (discover.py, exact instead of through an LSH index)
  value    encoded as the authors' encode_data (spaces to _, signs to *, every digit to @, lower case) and embedded by
           fastText: the mean of the word's and its character n-grams' vectors. The .bin file is read in place (memmap)
"""
import json, mmap, re, sys, time, pathlib, struct
import numpy as np, pandas as pd

SAMPLE, SEED = 1000, 0
VALID = set('!?*\\/+-:;\'"#~<>`%$&@€[]{}0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz., ')
NUM, SIGN = re.compile("[0-9]"), re.compile(r"""[\.!\?*\\/+\-:;'"#~<>`%$&@€\[\]{}]""")


def encode(v):
    return NUM.sub("@", SIGN.sub("*", "".join(c for c in v if c in VALID).replace(" ", "_"))).lower() or "_"


class FastText:
    def __init__(self, path, words):
        """words: the only ones looked up in the vocabulary"""
        f = open(path, "rb"); magic, version = struct.unpack("<ii", f.read(8)); assert magic == 793712314, "not a fastText model"
        a = struct.unpack("<12i", f.read(48)); f.read(8); self.dim, self.bucket, self.minn, self.maxn = a[0], a[8], a[9], a[10]
        size, self.nwords, _, _, prune = struct.unpack("<iiiqq", f.read(28)); self.id = {}; need = {w.encode() for w in words}
        p = f.tell(); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        for i in range(size):
            e = mm.find(b"\0", p); w = mm[p:e]; p = e + 10  # the word, its count (8 bytes), its type (1 byte)
            if w in need: self.id[w.decode()] = i
        mm.close(); assert prune <= 0; f.seek(p); quant = f.read(1) != b"\0"; assert not quant
        m, n = struct.unpack("<qq", f.read(16)); assert n == self.dim and m == self.nwords + self.bucket, (m, n, self.nwords, self.bucket)
        self.M = np.memmap(path, np.float32, "r", f.tell(), (m, n)); self.info = dict(dim=self.dim, words=self.nwords, buckets=self.bucket, ngrams=(self.minn, self.maxn), version=version)

    def rows(self, w):
        out = [self.id[w]] if w in self.id else []; b = ("<" + w + ">").encode(); L = len(b)
        for i in range(L):
            h = 2166136261
            for j in range(i, min(i + self.maxn, L)):
                h = ((h ^ b[j]) * 16777619) & 0xFFFFFFFF; n = j - i + 1
                if n >= self.minn and not (n == 1 and (i == 0 or j == L - 1)): out.append(self.nwords + h % self.bucket)
        return out

    def vector(self, w):
        r = self.rows(w); return np.asarray(self.M[np.array(r)]).mean(0) if r else np.zeros(self.dim, np.float32)


def main():
    sys.path.insert(0, str(pathlib.Path(__file__).parent)); from discover import Lake
    lake = Lake(sys.argv[1]); out = pathlib.Path(sys.argv[3]); rng = np.random.default_rng(SEED); t0 = time.perf_counter(); cols = []
    for t, c in zip(lake.c.t, lake.c.col):
        s = lake.df[t][c].dropna().to_numpy(); s = s if len(s) <= SAMPLE else s[rng.choice(len(s), SAMPLE, replace=False)]
        u, n = np.unique([encode(str(v).strip().removesuffix(".0")) for v in s], return_counts=True); cols.append((u, n))
    words = sorted({w for u, _ in cols for w in u}); t1 = time.perf_counter(); m = FastText(sys.argv[2], words); t2 = time.perf_counter(); print(m.info, len(words), "values", len(m.id), "in the vocabulary", flush=True)
    V = {w: m.vector(w) for w in words}; E = np.array([np.average([V[w] for w in u], 0, n) for u, n in cols]); E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    sec = dict(encode_s=t1 - t0, model_s=t2 - t1, embed_s=time.perf_counter() - t2, embeddings_s=time.perf_counter() - t0); print(sec)
    out.mkdir(parents=True, exist_ok=True); np.save(out / "E.npy", E.astype(np.float32)); json.dump(sec, open(out / "time.json", "w"))


if __name__ == "__main__":
    main()
