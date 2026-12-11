"""
Master: MSMP+ and the Alternative variant in ONE file - the code behind all reported results and figures.

Self-contained copy of what the project modules do for these two variants (paths.py, lsh.py, msmp_plus.py,
qgram_key_matching.py, msm_features.py, msm_title.py, clustering.py, pipeline_evaluation.py). The modules
remain the code that is actually used; this file leaves out everything the two variants do not need
(learned key matching, token values, the other variants, the k and fixed-tuning experiments, figures).

Pipeline per bootstrap and per LSH setting r (and r = "all pairs" = no LSH):
  1  cleaning      MSMP+: inch / hz spellings unified, lowercase.  Alternative (titles): also shop names and
                   diagonal statements removed, hyphens glued, other punctuation dropped.
  2  LSH           MSMP+: one binary vector of title model words + value numbers (Algorithm 1),
                   k = |MW| / 2 min-hashes.  Alternative: two indexes (rare title model words with 4-character
                   pieces; spec tokens), k = 120 each, same r for both, candidate if either
                   index finds the pair.
  3  features      published MSM (identical for both): padded 3-grams, key pairs above gamma, avgSim, mwPerc.
  4  title (TMWM)  MSMP+: published (quick accept first).  Alternative: refined (conflict check first,
                   suffix variants agree, spec-word rules, partners).
  5  hSim          published formula (identical).
  6  clustering    single linkage up to epsilon; same shop, different brand and non-candidate = infinity.
  7  tuning        gamma, alpha, mu, epsilon jointly by train clustering F1; evaluated on test.
Split: product-level bootstrap stratified by duplicate / non-duplicate product (our reading of MSM).

Usage:  python Master.py        (5 bootstraps in parallel, about 25 minutes)
Output: results/master_results.csv and a printed table of test F1 per r.
        main.py runs this file and then draws all figures and the area-under-the-curve numbers.
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "TVs-all-merged.json"
RESULTS = ROOT / "results"

# ================================================================ parameters
N_BOOTSTRAPS = 5
R_VALUES = {"alternative": [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 60],
            "msmp+": [2, 3, 4, 5, 6, 7, 8, 10, 12]}
GAMMAS = [0.6, 0.7, 0.8, 0.9]                     # key-match threshold
ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.01]          # title quick accept (1.01 = never)
MUS = [0.3, 0.4, 0.5, 0.65, 0.8, 0.9, 1.0]        # weight of the title in hSim
EPSILONS = np.round(np.arange(0.0, 0.905, 0.025), 3)   # clustering threshold
BETA, DELTA, LETTERS_CLOSE = 0.0, 0.5, 0.5        # TMWM: cosine weight, model-word weight, "letters nearly equal"
Q = 3                                             # q-gram length

# name: (refined title rules, which LSH and title cleaning)
VARIANTS = {"MSMP+": (False, "msmp+"), "Alternative variant": (True, "alternative")}


# ================================================================ data and brands
def load_offers() -> list:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    return [offer for offers in data.values() for offer in offers]


BRAND_KEYS = ("Brand", "Brand Name", "Brand Name:")
EXTRA_BRANDS = {"insignia", "dynex", "tcl", "contex", "venturer", "elite", "avue", "curtisyoung",
                "azend", "hiteker", "gpx", "viore"}       # Best Buy brands never given in a Brand feature


def brand_vocabulary(offers) -> set:
    return {o["featuresMap"][k].split()[0].lower()
            for o in offers for k in BRAND_KEYS if k in o["featuresMap"]} | EXTRA_BRANDS


def offer_brand(offer, vocabulary):
    """First word of the Brand feature, else the first title word that is a known brand."""
    for k in BRAND_KEYS:
        if k in offer["featuresMap"]:
            return offer["featuresMap"][k].split()[0].lower()
    return next((w for w in clean_title(offer["title"]) if w in vocabulary), None)


# ================================================================ 1. cleaning
# MSMP+ (Sect. 3.1, Table 1): inch and hertz spellings unified, lowercase, nothing else
INCH_PAPER = re.compile(r"(\d)[\s\-]*(?:inches\b|inch\b|\"|''|″)")
HERTZ_PAPER = re.compile(r"(\d)[\s\-]*(?:hertz|hz)\b")


@lru_cache(maxsize=None)
def clean_plain(text: str) -> tuple:
    t = HERTZ_PAPER.sub(r"\1hz", INCH_PAPER.sub(r"\1inch", text.lower()))
    return tuple(t.split())


# Alternative variant (its titles and its LSH)
SHOP_NAMES = re.compile(r"newegg\.com|best ?buy|thenerds\.net|amazon\.com|\bamazon\b")
DIAGONAL = re.compile(r"\(?\s*[\d.\-/]+\s*(?:\"|inch(?:es)?|in\.?)?\s*diag(?:onal|\.)?\s*\)?")
INCH = re.compile(r"(\d)\s*(?:\"|-?\s?inch(?:es)?\b|-?\s?in\b\.?)")
HERTZ = re.compile(r"(\d)\s*-?\s?(?:hz|hertz)\b")
UNIT_WORD = re.compile(r"^(\d+(?:\.\d+)?)(inch|hz|p|i|k)$")


@lru_cache(maxsize=None)
def clean_title(title: str) -> tuple:
    t = title.lower()
    t = SHOP_NAMES.sub(" ", t)
    t = DIAGONAL.sub(" ", t)
    t = INCH.sub(r"\1inch", t)
    t = HERTZ.sub(r"\1hz", t)
    t = re.sub(r"(?<=\w)[-/](?=\w)", "", t)        # lc-60le650u -> lc60le650u
    t = re.sub(r"[^a-z0-9.\s]", " ", t)            # other punctuation -> space
    words = [w.strip(".") for w in t.split()]
    return tuple(w for w in words if w)


# model words
TITLE_MW = re.compile(r"[a-z0-9]*(?:[0-9]+[^0-9, ]+|[^0-9, ]+[0-9]+)[a-z0-9]*")   # MSM regex (MSMP+ variant)
VALUE_MW = re.compile(r"^(\d+(?:\.\d+)?)[a-z]*$")                              # number, optional unit


def is_title_mw(word: str) -> bool:
    return bool(TITLE_MW.fullmatch(word))


def is_model_word(word: str) -> bool:                                          # Alternative: letters and digits
    return bool(re.search(r"[a-z]", word)) and bool(re.search(r"\d", word))


# ================================================================ 2a. LSH of MSMP+
def title_mws(offer) -> set:
    return {w for w in clean_plain(offer["title"]) if is_title_mw(w)}


def value_words(offer) -> set:
    return {w for v in offer["featuresMap"].values() for w in clean_plain(v)}


def value_mws(offer) -> set:
    return {m.group(1) for w in value_words(offer) if (m := VALUE_MW.match(w))}


def binary_vectors(offers) -> tuple:
    """Algorithm 1: b_p[mw] = 1 for p's title MWs, p's value MWs, and p's value words that are a title MW of any offer."""
    titles = [title_mws(o) for o in offers]
    values = [value_mws(o) for o in offers]
    all_title = set().union(*titles)
    vocabulary = sorted(all_title | set().union(*values))
    index = {mw: j for j, mw in enumerate(vocabulary)}
    ones = [{index[mw] for mw in t | v | (value_words(o) & all_title)} for o, t, v in zip(offers, titles, values)]
    return vocabulary, ones


def is_prime(n: int) -> bool:
    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))


def minhash_plus(ones, size, seed=2) -> np.ndarray:
    """k = size // 2 functions h(x) = (a + b x) mod p, p a random prime > k."""
    rng = random.Random(seed)
    k = size // 2
    p = rng.choice([n for n in range(k + 1, 2 * k + 1) if is_prime(n)])
    a = np.array([rng.randrange(1, p) for _ in range(k)], dtype=np.int64)
    b = np.array([rng.randrange(1, p) for _ in range(k)], dtype=np.int64)
    signatures = np.full((len(ones), k), -1, dtype=np.int64)
    for i, rows in enumerate(ones):
        if rows:
            x = np.array(sorted(rows), dtype=np.int64)
            signatures[i] = ((a[:, None] + b[:, None] * x[None, :]) % p).min(axis=1)
    return signatures


# ================================================================ 2b. LSH of the Alternative variant
N_HASHES, TAU_WORDS, TAU_SHINGLES, SHINGLE = 120, 10, 20, 4
P = 2_147_483_647
PANEL_TYPES = {"led": "led", "ledlcd": "led", "lcd": "lcd", "plasma": "plasma", "oled": "oled"}


def model_word_sets(offers) -> list:
    """Rare title model words (in <= TAU_WORDS offers), each plus its rare 4-character pieces."""
    words = [{w for w in clean_title(o["title"]) if is_model_word(w)} for o in offers]
    word_df = Counter(w for s in words for w in s)
    words = [{w for w in s if word_df[w] <= TAU_WORDS} for s in words]
    shingles = [{w[i:i + SHINGLE] for w in s if len(w) > SHINGLE for i in range(len(w) - SHINGLE + 1)} for s in words]
    shingle_df = Counter(x for s in shingles for x in s)
    return [s | {x for x in sh if shingle_df[x] <= TAU_SHINGLES} for s, sh in zip(words, shingles)]


def spec_sets(offers, brands) -> list:
    sets = []
    for o, brand in zip(offers, brands):
        tokens = {f"brand:{brand}"} if brand else set()
        for w in clean_title(o["title"]):
            if m := re.fullmatch(r"(\d+(?:\.\d+)?)inch", w):
                tokens.add(f"size:{round(float(m.group(1)))}")
            elif re.fullmatch(r"\d{3,4}[pi]|[248]k", w):
                tokens.add(f"res:{w}")
            elif re.fullmatch(r"\d+hz", w):
                tokens.add(f"hz:{w}")
            elif w in PANEL_TYPES:
                tokens.add(f"type:{PANEL_TYPES[w]}")
        sets.append(tokens)
    return sets


def minhash_alternative(sets, n=N_HASHES, seed=0) -> np.ndarray:
    vocabulary = {t: j for j, t in enumerate(sorted({t for s in sets for t in s}))}
    rng = np.random.default_rng(seed)
    a = rng.integers(1, P, size=n, dtype=np.int64)
    b = rng.integers(0, P, size=n, dtype=np.int64)
    signatures = np.full((len(sets), n), -1, dtype=np.int64)
    for i, s in enumerate(sets):
        if s:
            ids = np.array([vocabulary[t] for t in s], dtype=np.int64)
            signatures[i] = ((a[:, None] * ids[None, :] + b[:, None]) % P).min(axis=1)
    return signatures


# ================================================================ 2c. banding (both LSHs)
def banding_pairs(signatures, ids, r) -> set:
    """Pairs of offers in `ids` that share all r rows of at least one band (bucket = the band's values)."""
    pairs = set()
    for band in range(signatures.shape[1] // r):
        buckets = defaultdict(list)
        for i in ids:
            row = signatures[i, band * r:(band + 1) * r]
            if row[0] >= 0:
                buckets[row.tobytes()].append(i)
        for members in buckets.values():
            pairs.update(combinations(sorted(members), 2))
    return pairs


def candidates(kind, ids, r) -> set:
    if kind == "msmp+":
        k = SIG_PLUS.shape[1]
        pairs = banding_pairs(SIG_PLUS[:, : (k // r) * r], ids, r)
    else:
        pairs = banding_pairs(SIG_WORDS, ids, r) | banding_pairs(SIG_SPECS, ids, r)
    return {(i, j) for i, j in pairs if SHOPS[i] != SHOPS[j]}


# ================================================================ 3. MSM features (identical for both)
PAD = "\x01"
COMMA_SLASH = re.compile(r"[,/]")


def qgrams(text: str) -> Counter:
    text = PAD * (Q - 1) + text + PAD * (Q - 1)          # padded, as in MSM
    return Counter(text[i:i + Q] for i in range(len(text) - Q + 1))


@lru_cache(maxsize=None)
def clean_msm(text: str) -> str:
    """MSMP+ cleaning, then MSM: commas, slashes and white space removed."""
    return COMMA_SLASH.sub("", "".join(clean_plain(text)))


def msm_sim(a: str, b: str) -> float:
    """calcSim: (n_a + n_b - q-gram distance) / (n_a + n_b) on the cleaned strings."""
    ga, gb = qgrams(clean_msm(a)), qgrams(clean_msm(b))
    total = sum(ga.values()) + sum(gb.values())
    return (total - sum((ga - gb).values()) - sum((gb - ga).values())) / total


@lru_cache(maxsize=None)
def key_sim(key_a: str, key_b: str) -> float:
    return msm_sim(key_a, key_b)


def value_model_words(values) -> set:
    return {m.group(1) for v in values for w in clean_plain(v) if (m := VALUE_MW.match(COMMA_SLASH.sub("", w)))}


def features_per_gamma(fa: dict, fb: dict) -> dict:
    """{gamma: (m / minFeatures, avgSim, mwPerc)}: every key pair above gamma matches (keys may match several)."""
    key_pairs = sorted(((s, ka, kb) for ka in fa for kb in fb if (s := key_sim(ka, kb)) > min(GAMMAS)), reverse=True)
    value_sims, out = {}, {}
    for g in GAMMAS:
        matched = [(ka, kb, s) for s, ka, kb in key_pairs if s > g]
        for ka, kb, _ in matched:
            if (ka, kb) not in value_sims:
                value_sims[ka, kb] = msm_sim(fa[ka], fb[kb])
        weight = sum(s for _, _, s in matched)
        avg_sim = sum(s * value_sims[ka, kb] for ka, kb, s in matched) / weight if weight > 0 else 0.0
        used_a, used_b = {ka for ka, _, _ in matched}, {kb for _, kb, _ in matched}
        words_a = value_model_words(fa[k] for k in fa if k not in used_a)
        words_b = value_model_words(fb[k] for k in fb if k not in used_b)
        union = words_a | words_b
        mw_perc = len(words_a & words_b) / len(union) if union else 0.0
        min_features = min(len(fa), len(fb))
        out[g] = (len(matched) / min_features if min_features else 0.0, avg_sim, mw_perc)
    return out


def feature_arrays(pairs) -> dict:
    """{gamma: {"share", "avg", "mw"}} as arrays over the pairs."""
    columns = {g: {"share": [], "avg": [], "mw": []} for g in GAMMAS}
    for i, j in pairs:
        for g, (share, avg, mw) in features_per_gamma(OFFERS[i]["featuresMap"], OFFERS[j]["featuresMap"]).items():
            columns[g]["share"].append(share)
            columns[g]["avg"].append(avg)
            columns[g]["mw"].append(mw)
    return {g: {k: np.array(v) for k, v in col.items()} for g, col in columns.items()}


# ================================================================ 4. title (TMWM)
@lru_cache(maxsize=None)
def levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def norm_lv(a: str, b: str) -> float:
    longest = max(len(a), len(b))
    return levenshtein(a, b) / longest if longest else 0.0


def avg_lv_sim(pairs) -> float:
    top = bottom = 0.0
    for x, y in pairs:
        weight = len(x) + len(y)
        top += (1 - norm_lv(x, y)) * weight
        bottom += weight
    return top / bottom if bottom else 0.0


def split_model_word(word: str) -> tuple:
    """'un46es6580' -> letter part 'unes', digit part '466580'."""
    return re.sub(r"[\d.]", "", word), re.sub(r"\D", "", word)


def spec_words_conflict(x: str, y: str) -> bool:
    """Alternative: model numbers always conflict; sizes only if > 1 inch apart; resolutions yes; Hz and k never."""
    mx, my = UNIT_WORD.match(x), UNIT_WORD.match(y)
    if not (mx and my):
        return True
    if mx.group(2) == "inch":
        return abs(float(mx.group(1)) - float(my.group(1))) > 1.0
    return mx.group(2) in ("p", "i")


def title_parts(title_a: str, title_b: str, refined: bool) -> tuple:
    """(conflict, cosine, graded similarity) of two titles."""
    clean, model_word = (clean_title, is_model_word) if refined else (clean_plain, is_title_mw)
    words_a, words_b = clean(title_a), clean(title_b)
    set_a, set_b = set(words_a), set(words_b)
    cos = len(set_a & set_b) / (len(set_a) * len(set_b)) ** 0.5 if set_a and set_b else 0.0

    agreeing, differing = [], []
    for x in {w for w in words_a if model_word(w)}:
        letters_x, digits_x = split_model_word(x)
        for y in {w for w in words_b if model_word(w)}:
            letters_y, digits_y = split_model_word(y)
            if norm_lv(letters_x, letters_y) >= LETTERS_CLOSE:
                continue                                       # unrelated words
            if digits_x == digits_y or (refined and (x.startswith(y) or y.startswith(x))):
                agreeing.append((x, y))                        # same word (Alternative: or a suffix variant)
            elif not refined or spec_words_conflict(x, y):
                differing.append((x, y))

    sim = BETA * cos + (1 - BETA) * avg_lv_sim((x, y) for x in words_a for y in words_b)
    if agreeing:
        sim = DELTA * avg_lv_sim(agreeing) + (1 - DELTA) * sim
    if refined:   # Alternative: a word with an agreeing partner cannot cause a conflict
        partners_a, partners_b = {x for x, _ in agreeing}, {y for _, y in agreeing}
        conflict = any(x not in partners_a and y not in partners_b for x, y in differing)
    else:
        conflict = bool(differing)
    return conflict, cos, sim


def title_arrays(pairs, refined) -> dict:
    conflict, cos, graded = zip(*(title_parts(OFFERS[i]["title"], OFFERS[j]["title"], refined) for i, j in pairs))
    return {"conflict": np.array(conflict), "cos": np.array(cos), "graded": np.array(graded)}


# ================================================================ 5. hSim
def h_sim(f, t, alpha, mu, refined) -> np.ndarray:
    """MSM hSim for all pairs at once. MSMP+: quick accept first; Alternative: conflict check first."""
    accept = t["cos"] > alpha
    if refined:
        title = np.where(t["conflict"], -1.0, np.where(accept, 1.0, t["graded"]))
    else:
        title = np.where(accept, 1.0, np.where(t["conflict"], -1.0, t["graded"]))
    without_title = f["share"] * f["avg"] + (1 - f["share"]) * f["mw"]
    theta_1 = (1 - mu) * f["share"]
    with_title = theta_1 * f["avg"] + (1 - mu - theta_1) * f["mw"] + mu * title
    return np.where(title == -1, without_title, with_title)


# ================================================================ 6. clustering
class Clusters:
    """Union-find; a merge is refused for same shop, different known brand, or a non-candidate pair (infinity)."""

    def __init__(self, allowed=None):
        self.allowed = allowed
        self.parent, self.members, self.shops, self.brands = {}, {}, {}, {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x], self.members[x] = x, [x]
            self.shops[x] = {SHOPS[x]}
            self.brands[x] = {BRANDS[x]} if BRANDS[x] else set()
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def merge(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri == rj or self.shops[ri] & self.shops[rj]:
            return None
        if self.brands[ri] and self.brands[rj] and not self.brands[ri] & self.brands[rj]:
            return None
        if self.allowed is not None and any((min(x, y), max(x, y)) not in self.allowed
                                            for x in self.members[ri] for y in self.members[rj]):
            return None
        if len(self.members[ri]) < len(self.members[rj]):
            ri, rj = rj, ri
        merged = (list(self.members[ri]), self.members[rj])
        self.parent[rj] = ri
        self.members[ri] += self.members.pop(rj)
        self.shops[ri] |= self.shops.pop(rj)
        self.brands[ri] |= self.brands.pop(rj)
        return merged

    def groups(self):
        return [m for root, m in self.members.items() if self.parent[root] == root and len(m) > 1]


def cluster(edges, epsilon, allowed=None) -> list:
    """edges = [(distance, i, j)] sorted; merge from the closest pair until distance > epsilon."""
    clusters = Clusters(allowed)
    for distance, i, j in edges:
        if distance > epsilon:
            break
        clusters.merge(i, j)
    return clusters.groups()


def sweep_epsilon(edges, truth, allowed=None) -> list:
    """(epsilon, precision, recall, F1) for every epsilon in one pass over the edges."""
    clusters = Clusters(allowed)
    n_predicted = n_correct = k = 0
    results = []
    for epsilon in EPSILONS:
        while k < len(edges) and edges[k][0] <= epsilon:
            _, i, j = edges[k]
            k += 1
            if merged := clusters.merge(i, j):
                a, b = merged
                n_predicted += len(a) * len(b)
                n_correct += sum((min(x, y), max(x, y)) in truth for x in a for y in b)
        precision = n_correct / n_predicted if n_predicted else 0.0
        recall = n_correct / len(truth) if truth else 0.0
        f1 = 2 * precision * recall / (precision + recall) if n_correct else 0.0
        results.append((epsilon, precision, recall, f1))
    return results


def precision_recall_f1(clusters, truth) -> tuple:
    predicted = {tuple(sorted(p)) for c in clusters for p in combinations(c, 2)}
    tp = len(predicted & truth)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(truth) if truth else 0.0
    return precision, recall, 2 * precision * recall / (precision + recall) if tp else 0.0


# ================================================================ data, signatures (once, at import)
OFFERS = load_offers()
SHOPS = [o["shop"] for o in OFFERS]
_VOCABULARY = brand_vocabulary(OFFERS)
BRANDS = [offer_brand(o, _VOCABULARY) for o in OFFERS]
_MW, _ONES = binary_vectors(OFFERS)
SIG_PLUS = minhash_plus(_ONES, len(_MW))
SIG_WORDS = minhash_alternative(model_word_sets(OFFERS), seed=0)
SIG_SPECS = minhash_alternative(spec_sets(OFFERS, BRANDS), seed=1)
OFFERS_OF = {}
for _i, _o in enumerate(OFFERS):
    OFFERS_OF.setdefault(_o["modelID"], set()).add(_i)
STRATA = (sorted(m for m, ids in OFFERS_OF.items() if len({SHOPS[i] for i in ids}) > 1),    # duplicate products
          sorted(m for m, ids in OFFERS_OF.items() if len({SHOPS[i] for i in ids}) == 1))   # non-duplicate products


# ================================================================ 7. split, tuning, evaluation
def split(b) -> tuple:
    """Product-level bootstrap, stratified: products drawn with replacement, their offers stay together."""
    rng = random.Random(b)
    train = set()
    for group in STRATA:
        for product in set(rng.choices(group, k=len(group))):
            train |= OFFERS_OF[product]
    return train, set(range(len(OFFERS))) - train


def cross_shop_pairs(ids) -> list:
    ids = sorted(ids)
    return [(i, j) for a, i in enumerate(ids) for j in ids[a + 1:] if SHOPS[i] != SHOPS[j]]


def edges_for(cands, index, distance) -> list:
    return sorted((distance[index[p]], *p) for p in cands)


def run_bootstrap(b) -> list:
    train, test = split(b)
    sets = {}
    for name, ids in (("train", train), ("test", test)):
        pairs = cross_shop_pairs(ids)
        sets[name] = {"ids": ids, "pairs": pairs, "index": {p: k for k, p in enumerate(pairs)},
                      "truth": {p for p in pairs if OFFERS[p[0]]["modelID"] == OFFERS[p[1]]["modelID"]}}
    features = {name: feature_arrays(s["pairs"]) for name, s in sets.items()}      # shared by both variants
    tr, te = sets["train"], sets["test"]
    rows = []
    for variant, (refined, kind) in VARIANTS.items():
        title = {name: title_arrays(s["pairs"], refined) for name, s in sets.items()}
        for r in R_VALUES[kind] + [None]:
            cands = {name: set(s["pairs"]) if r is None else candidates(kind, s["ids"], r) for name, s in sets.items()}
            allowed = {name: cands[name] if r is not None else None for name in cands}
            best = None
            for g in GAMMAS:                                   # joint grid, F1 of the clustering on train
                for a in ALPHAS:
                    for m in MUS:
                        d = 1 - h_sim(features["train"][g], title["train"], a, m, refined)
                        top = max(sweep_epsilon(edges_for(cands["train"], tr["index"], d), tr["truth"],
                                                allowed["train"]), key=lambda x: x[3])
                        if best is None or top[3] > best[0][3]:
                            best = (top, g, a, m)
            (epsilon, _, _, train_f1), gamma, alpha, mu = best
            d = 1 - h_sim(features["test"][gamma], title["test"], alpha, mu, refined)
            precision, recall, f1 = precision_recall_f1(
                cluster(edges_for(cands["test"], te["index"], d), epsilon, allowed["test"]), te["truth"])
            found = len(cands["test"] & te["truth"])
            pc, pq = found / len(te["truth"]), found / len(cands["test"]) if cands["test"] else 0.0
            rows.append({"bootstrap": b, "variant": variant, "r": "all pairs" if r is None else r,
                         "fraction of comparisons": len(cands["test"]) / len(te["pairs"]),
                         "PC": pc, "PQ": pq, "F1*": 2 * pc * pq / (pc + pq) if found else 0.0,
                         "gamma": gamma, "alpha": alpha, "mu": mu, "epsilon": epsilon,
                         "precision": precision, "recall": recall, "F1": f1, "train F1": train_f1})
    return rows


def main():
    with Pool(N_BOOTSTRAPS) as pool:
        results = pd.DataFrame([row for rows in pool.map(run_bootstrap, range(N_BOOTSTRAPS)) for row in rows])
    results.to_csv(RESULTS / "master_results.csv", index=False)
    table = results.pivot_table(index="r", columns="variant", values=["fraction of comparisons", "PC", "F1"],
                                aggfunc="mean", sort=False)
    print(table.round(3).to_string())
    print(f"\nwritten: {RESULTS / 'master_results.csv'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
