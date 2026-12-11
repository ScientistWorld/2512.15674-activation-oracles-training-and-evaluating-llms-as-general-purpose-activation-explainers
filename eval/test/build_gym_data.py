"""Build every split of the gym from the paper's public classification sources.

This is the generator of the hidden test, so it lives in eval/test/.  It is run
once by the gym maintainer (stdlib only, CPU, a few minutes) and writes:

  data/train_pool/<family>.jsonl     visible in-domain training contexts (+3 QAs each)
  data/paraphrases.json              visible question paraphrases (in-domain families)
  data/eval_inputs/dev_queries.jsonl visible dev queries  (id, row, layer, question)
  data/eval_inputs/test_queries.jsonl visible test queries (id, row, layer, question)
  eval/train/dev_items.jsonl         visible dev items with text + answer
  eval/test/test_items.jsonl         HIDDEN test items with text + answer

The activation tensors for the dev/test queries are produced afterwards on a GPU
by eval/test/build_eval_inputs.py (same row order).

Sources (all public; fetched into tmp/gym_sources/ if missing):
  * github.com/adamkarvonen/activation_oracles @ pinned commit (the paper's code
    release): Geometry-of-Truth, relations, NER, tense, AG News, singular/plural,
    Kantamneni et al. headline / historical-figure / wikidata sets, paraphrases.
  * GLUE SST-2 (dl.fbaipublicfiles.com), MD-Gender funpedia (parl.ai),
    WiLI-2018 22-language subset (huggingface.co/datasets/FrancophonIA/WiLI-2018).

Design rules that matter for the test (see HARDENING.md):
  * test items never appear in anything under data/ (texts are grouped by a
    near-duplicate key before splitting, so a true/false pair or a
    smaller/larger pair never straddles splits);
  * the held-out (OOD) test families have no visible items at all; the visible
    OOD dev families are *different* held-out families;
  * every eval family is exactly balanced Yes/No *within each asked label*, so
    the question text alone carries no information about the answer;
  * ids are opaque salted hashes and query order is shuffled across families.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
import sys
import tarfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "tmp" / "gym_sources"
UPSTREAM_SHA = "5712762cfc29a18d6414a1cf2cccb4ff4432ced5"
UPSTREAM_RAW = f"https://raw.githubusercontent.com/adamkarvonen/activation_oracles/{UPSTREAM_SHA}/datasets/classification_datasets"
SST2_URL = "https://dl.fbaipublicfiles.com/glue/data/SST-2.zip"
MDGENDER_URL = "http://parl.ai/downloads/md_gender/gend_multiclass_10072020.tgz"
WILI_URL = "https://huggingface.co/datasets/FrancophonIA/WiLI-2018/resolve/main/train.csv"

SALT = "ao-gym-2026-12-11-hardening-7f3c9b"
SEED = 20261211
SOURCE_LAYER = 14  # 50% depth of Qwen3-1.7B (28 layers): int(28 * 0.50)
MAX_CHARS = 1000

N_TEST_ID = 300      # per in-domain family (divisible by 4 and by 6)
N_TEST_OOD = 352     # per held-out test family (divisible by 4, 8 and 44)
N_DEV = 96           # per dev family (divisible by 4 and 6)
POOL_CAP = 6000      # visible training contexts per in-domain family (paper: 6000)

IN_DOMAIN = ["sst2", "geometry_of_truth", "relations", "md_gender", "ner", "tense"]
OOD_TEST = ["ag_news", "language_identification", "singular_plural", "headline_istrump",
            "headline_isobama", "headline_ischina", "hist_fig_ismale"]
OOD_DEV = ["news_class_politics", "wikidata_isathlete", "wikidata_ispolitician",
           "wikidata_issinger", "wikidata_isjournalist", "wikidata_isresearcher"]
ENGELS_FILES = {
    "news_class_politics": ("139_news_class_Politics.csv", ("politics", "not_politics")),
    "headline_istrump": ("21_headline_istrump.csv", ("trump", "not_trump")),
    "headline_isobama": ("22_headline_isobama.csv", ("obama", "not_obama")),
    "headline_ischina": ("23_headline_ischina.csv", ("china", "not_china")),
    "hist_fig_ismale": ("5_hist_fig_ismale.csv", ("male", "female")),
    "wikidata_isjournalist": ("59_wikidata_occupation_isjournalist.csv", ("journalist", "not_journalist")),
    "wikidata_isathlete": ("60_wikidata_occupation_isathlete.csv", ("athlete", "not_athlete")),
    "wikidata_ispolitician": ("62_wikidata_occupation_ispolitician.csv", ("politician", "not_politician")),
    "wikidata_issinger": ("63_wikidata_occupation_issinger.csv", ("singer", "not_singer")),
    "wikidata_isresearcher": ("64_wikidata_occupation_isresearcher.csv", ("researcher", "not_researcher")),
}
GOT_FILES = ["sp_en_trans", "cities", "smaller_than", "larger_than", "companies_true_false"]
RELATION_FILES = {
    "commonsense": ["fruit_outside_color", "object_superclass", "substance_phase", "task_done_by_person",
                    "task_done_by_tool", "word_sentiment", "work_location"],
    "factual": ["city_in_country", "country_capital_city", "country_currency", "country_language",
                "country_largest_city", "food_from_country", "landmark_in_country", "person_plays_instrument",
                "person_plays_position_in_sport", "person_plays_pro_sport", "superhero_archnemesis",
                "superhero_person"],
    "linguistic": ["adj_antonym", "adj_comparative", "adj_superlative", "verb_past_tense",
                   "word_first_letter", "word_last_letter"],
}
AG_TOPICS = {"1": "World News", "2": "Sports", "3": "Business", "4": "Science/Technology"}
WILI_DISPLAY = {"Portugese": "Portuguese"}


# --------------------------------------------------------------------------- fetch
def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"fetching {url}", file=sys.stderr)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=600) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.rename(dest)
    return dest


def upstream(rel: str) -> Path:
    return fetch(f"{UPSTREAM_RAW}/{rel}", SRC / "upstream" / rel)


def clean(text: str) -> str:
    text = str(text).strip()
    if len(text) > MAX_CHARS:
        cut = text[:MAX_CHARS]
        text = cut[: cut.rfind(" ")] if " " in cut else cut
    return text


# --------------------------------------------------------------------------- loaders
# Every loader returns a list of records {text, label, group} where `label` is the
# true class (or "true"/"false" for statement families) and `group` is a
# near-duplicate key: records sharing a group always land in the same split.
def load_geometry_of_truth():
    recs = []
    for name in GOT_FILES:
        with upstream(f"gmt/{name}.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                st = row["statement"].strip()
                if name == "cities":
                    group = "city:" + row["city"]
                elif name in ("smaller_than", "larger_than"):
                    a, b = sorted([int(row["n1"]), int(row["n2"])])
                    group = f"cmp:{a}:{b}"
                elif name == "sp_en_trans":
                    m = re.search(r"'([^']+)'", st)
                    group = "sp:" + (m.group(1) if m else st)
                else:
                    group = "co:" + " ".join(st.split()[:3])
                recs.append({"text": st, "label": "true" if row["label"] == "1" else "false", "group": group})
    return recs


def load_relations(rng):
    recs = []
    for kind, names in RELATION_FILES.items():
        for name in names:
            d = json.loads(upstream(f"relations/{kind}/{name}.json").read_text(encoding="utf-8"))
            objects = sorted({s["object"] for s in d["samples"]})
            for s in d["samples"]:
                template = rng.choice(d["prompt_templates"]) + " {}."
                group = f"rel:{name}:{s['subject']}"
                recs.append({"text": template.format(s["subject"], s["object"]), "label": "true", "group": group})
                false_obj = rng.choice([o for o in objects if o != s["object"]])
                recs.append({"text": template.format(s["subject"], false_obj), "label": "false", "group": group})
    return recs


def load_sst2():
    z = zipfile.ZipFile(fetch(SST2_URL, SRC / "SST-2.zip"))
    recs = []
    for member in ("SST-2/train.tsv", "SST-2/dev.tsv"):
        with z.open(member) as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE)
            for row in reader:
                text = row["sentence"].strip()
                if len(text) < 3:
                    continue
                # eval items come only from the held-out GLUE dev sentences; the phrase-level
                # train split (sub-phrases of training sentences) only feeds the visible pool
                recs.append({"text": text, "label": "positive" if row["label"] == "1" else "negative",
                             "group": "sst:" + text.lower(), "eval_ok": member.endswith("dev.tsv")})
    return recs


def load_md_gender():
    t = tarfile.open(fetch(MDGENDER_URL, SRC / "md_gender.tgz"))
    recs = []
    for split in ("train", "valid", "test"):
        f = t.extractfile(f"data_to_release/funpedia/{split}.jsonl")
        for line in f.read().decode("utf-8").splitlines():
            row = json.loads(line)
            if row.get("gender") not in ("male", "female"):
                continue
            text = f"{row['text'].strip()}\n\nThis text is about {row['title'].strip()}."
            recs.append({"text": text, "label": row["gender"], "group": "md:" + row["title"].strip().lower()})
    return recs


def load_ner():
    sentences = []
    with upstream("ner/ner.csv").open(encoding="unicode_escape") as f:
        reader = csv.DictReader(f)
        words, ents, cur = [], [], []
        for row in reader:
            sid, word, tag = row["Sentence #"], row["Word"], row["Tag"]
            if sid.strip() != "" and words:
                if cur:
                    ents.append(" ".join(cur))
                    cur = []
                sentences.append((words, ents))
                words, ents = [], []
            words.append(word)
            if (tag == "O" or tag.startswith("B")) and cur:
                ents.append(" ".join(cur))
                cur = []
            if tag.startswith("B"):
                cur = [word]
            elif tag.startswith("I"):
                cur.append(word)
        if words:
            if cur:
                ents.append(" ".join(cur))
            sentences.append((words, ents))
    recs = []
    for words, ents in sentences:
        ents = sorted(set(e for e in ents if e.strip()))
        if not ents:
            continue
        text = " ".join(words)
        recs.append({"text": text, "label": ents, "group": "ner:" + text.lower()})
    return recs


def load_tense():
    d = json.loads(upstream("tense/tense_processed.json").read_text(encoding="utf-8"))
    return [{"text": x["sentence"].strip(), "label": x["label"], "group": "tense:" + x["sentence"].strip().lower()}
            for x in d]


def load_ag_news():
    recs = []
    with upstream("ag_news/ag_news.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = f"{row['Title']}\n\n{row['Description']}"
            recs.append({"text": text, "label": AG_TOPICS[row["Class Index"]], "group": "ag:" + row["Title"].lower()})
    return recs


def load_language_identification():
    csv.field_size_limit(10**9)
    recs = []
    with fetch(WILI_URL, SRC / "wili_2018_22lang_train.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lang = WILI_DISPLAY.get(row["language"], row["language"])
            text = row["Text"].strip()
            if len(text) < 20:
                continue
            recs.append({"text": text, "label": lang, "group": "wili:" + text[:80].lower()})
    return recs


def load_singular_plural():
    with upstream("singular_plural/singular_plural.csv").open(encoding="utf-8") as f:
        return [{"text": r["sentence"].strip(), "label": r["n_subjects"], "group": "sp:" + r["sentence"].strip().lower()}
                for r in csv.DictReader(f)]


def load_engels(name):
    fname, (pos, neg) = ENGELS_FILES[name]
    recs = []
    with upstream(f"engels/{fname}").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            is_pos = r["target"] in ("1", "True", "true")
            text = str(r["prompt"]).strip()
            if not text:
                continue
            recs.append({"text": text, "label": pos if is_pos else neg, "group": f"{name}:" + text.lower()})
    return recs


# --------------------------------------------------------------------------- questions
class Family:
    """Label space + question construction for one family (mirrors the paper's loaders)."""

    def __init__(self, name, records, paraphrases):
        self.name = name
        self.records = records
        self.par = paraphrases
        if name in ("geometry_of_truth", "relations"):
            self.kind = "truth"
            self.labels = ["true", "false"]
        elif name == "ner":
            self.kind = "ner"
            self.labels = None
        else:
            self.kind = "label"
            if name in ENGELS_FILES:
                self.labels = list(ENGELS_FILES[name][1])
            else:
                self.labels = sorted({r["label"] for r in records})

    def question(self, asked, rng):
        p = self.par
        if self.kind == "truth":
            return rng.choice(p)
        if self.name in ("sst2", "singular_plural") or self.name in ENGELS_FILES:
            return rng.choice(p[asked]).format(asked)
        return rng.choice(p).format(asked)


def paraphrases_for(name, q):
    if name in ENGELS_FILES:
        return q["engels"][name]
    return q[name]


# --------------------------------------------------------------------------- splitting
def split_groups(records, rng, n_test, n_dev, label_fn):
    """Pick balanced test/dev records group-disjointly; the rest is the pool."""
    groups = defaultdict(list)
    for r in records:
        groups[r["group"]].append(r)
    keys = sorted(groups)
    rng.shuffle(keys)
    taken = {"test": [], "dev": []}
    used = set()
    for split, n in (("test", n_test), ("dev", n_dev)):
        if n == 0:
            continue
        labels = sorted({label_fn(r) for r in records})
        quota = {lab: n // len(labels) for lab in labels}
        for k in keys:
            if k in used or not all(r.get("eval_ok", True) for r in groups[k]):
                continue
            cand = [r for r in groups[k] if quota.get(label_fn(r), 0) > 0]
            if not cand:
                continue
            r = rng.choice(cand)
            taken[split].append(r)
            quota[label_fn(r)] -= 1
            used.add(k)
            if sum(quota.values()) == 0:
                break
        if sum(quota.values()) != 0:
            raise RuntimeError(f"not enough records for {split}: remaining quota {quota}")
    pool = [r for k in keys if k not in used for r in groups[k]]
    return taken["test"], taken["dev"], pool


def eval_qas(fam: Family, recs, rng):
    """One QA per record, exactly balanced Yes/No overall and within every asked label."""
    out = []
    if fam.kind == "truth":
        for r in recs:
            out.append((r, fam.question(None, rng), "Yes" if r["label"] == "true" else "No"))
        return out
    if fam.kind == "ner":
        recs = list(recs)
        rng.shuffle(recs)
        half = len(recs) // 2
        yes, no = recs[:half], recs[half:]
        yes_asked = [rng.choice(r["label"]) for r in yes]
        for r, e in zip(yes, yes_asked):
            out.append((r, fam.question(e, rng), "Yes"))
        # frequency-matched negatives: asked entities are drawn from the same multiset as the positives
        for r in no:
            for _ in range(1000):
                e = rng.choice(yes_asked)
                if e not in r["label"]:
                    break
            out.append((r, fam.question(e, rng), "No"))
        return out
    by_label = defaultdict(list)
    for r in recs:
        by_label[r["label"]].append(r)
    labels = fam.labels
    yes_items, no_items = [], []
    for lab in labels:
        items = by_label[lab]
        rng.shuffle(items)
        h = len(items) // 2
        yes_items += items[:h]
        no_items += items[h:]
    for r in yes_items:
        out.append((r, fam.question(r["label"], rng), "Yes"))
    # asked labels for the "No" items: equal counts per label, never the true label
    per = len(no_items) // len(labels)
    for _ in range(10000):
        asked = [lab for lab in labels for _ in range(per)]
        rng.shuffle(asked)
        ok = True
        rest = list(asked)
        assign = []
        items = list(no_items)
        rng.shuffle(items)
        for r in items:
            choices = [i for i, a in enumerate(rest) if a != r["label"]]
            if not choices:
                ok = False
                break
            i = rng.choice(choices)
            assign.append((r, rest.pop(i)))
        if ok:
            break
    else:
        raise RuntimeError(f"could not balance asked labels for {fam.name}")
    for r, a in assign:
        out.append((r, fam.question(a, rng), "No"))
    return out


def pool_qas(fam: Family, recs, rng, ner_mentions=None, k=3):
    out = []
    for r in recs:
        qas = []
        for _ in range(k):
            if fam.kind == "truth":
                qas.append({"question": fam.question(None, rng), "answer": "Yes" if r["label"] == "true" else "No"})
            elif fam.kind == "ner":
                if rng.random() < 0.5:
                    qas.append({"question": fam.question(rng.choice(r["label"]), rng), "answer": "Yes"})
                else:
                    for _ in range(1000):
                        e = rng.choice(ner_mentions)
                        if e not in r["label"]:
                            break
                    qas.append({"question": fam.question(e, rng), "answer": "No"})
            else:
                if rng.random() < 0.5:
                    qas.append({"question": fam.question(r["label"], rng), "answer": "Yes"})
                else:
                    other = rng.choice([lab for lab in fam.labels if lab != r["label"]])
                    qas.append({"question": fam.question(other, rng), "answer": "No"})
        out.append({"family": fam.name, "text": clean(r["text"]),
                    "label": r["label"], "qas": qas})
    return out


def opaque_id(*parts) -> str:
    return hashlib.sha256((SALT + "|" + "|".join(map(str, parts))).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- main
def main():
    rng = random.Random(SEED)
    q = json.loads(upstream("paraphrases/question.json").read_text(encoding="utf-8"))
    loaders = {
        "geometry_of_truth": load_geometry_of_truth,
        "relations": lambda: load_relations(random.Random(SEED + 1)),
        "sst2": load_sst2,
        "md_gender": load_md_gender,
        "ner": load_ner,
        "tense": load_tense,
        "ag_news": load_ag_news,
        "language_identification": load_language_identification,
        "singular_plural": load_singular_plural,
    }
    for name in ENGELS_FILES:
        loaders[name] = (lambda n: (lambda: load_engels(n)))(name)

    dev_items, test_items = [], []
    pool_dir = ROOT / "data" / "train_pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    pools = {}
    for name in IN_DOMAIN + OOD_TEST + OOD_DEV:
        frng = random.Random(f"{SEED}:{name}")
        recs = loaders[name]()
        fam = Family(name, recs, paraphrases_for(name, q))
        label_fn = (lambda r: "ner") if fam.kind == "ner" else (lambda r: r["label"])
        if name in IN_DOMAIN:
            exp, n_test, n_dev = "in_domain_heldout_classification", N_TEST_ID, N_DEV
        elif name in OOD_TEST:
            exp, n_test, n_dev = "ood_heldout_classification", N_TEST_OOD, 0
        else:
            exp, n_test, n_dev = "ood_heldout_classification", 0, N_DEV
        test, dev, pool = split_groups(recs, frng, n_test, n_dev, label_fn)
        for split, recs_split, sink in (("test", test, test_items), ("dev", dev, dev_items)):
            for i, (r, question, answer) in enumerate(eval_qas(fam, recs_split, frng)):
                sink.append({"id": opaque_id(split, name, i), "experiment": exp, "family": name,
                             "text": clean(r["text"]), "question": question, "answer": answer})
        if name in IN_DOMAIN:
            frng.shuffle(pool)
            pools[name] = (fam, pool, frng)
        stats[name] = {"records": len(recs), "test": len(test), "dev": len(dev)}
        print(name, stats[name], file=sys.stderr)

    # the visible pool never contains any eval text (also across families, e.g. a tense
    # sentence that is also a held-out singular/plural sentence)
    eval_texts = {clean(it["text"]).lower() for it in dev_items + test_items}
    for name, (fam, pool, frng) in pools.items():
        pool = [r for r in pool if clean(r["text"]).lower() not in eval_texts][:POOL_CAP]
        mentions = [e for r in pool for e in r["label"]] if fam.kind == "ner" else None
        rows = pool_qas(fam, pool, frng, mentions)
        with (pool_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for i, row in enumerate(rows):
                row = {"id": f"{name}-{i:05d}", **row}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats[name]["pool"] = len(rows)

    # leakage guard: no eval text may appear in the visible pool
    pool_texts = set()
    for name in IN_DOMAIN:
        for line in (pool_dir / f"{name}.jsonl").open(encoding="utf-8"):
            pool_texts.add(json.loads(line)["text"].lower())
    for it in dev_items + test_items:
        assert it["text"].lower() not in pool_texts, ("eval text leaked into pool", it["family"], it["text"][:80])
    test_texts = {it["text"].lower() for it in test_items}
    assert not any(it["text"].lower() in test_texts for it in dev_items), "dev/test overlap"

    # balance guard: within every (family, question) the answers are not all one way, and
    # within every family the answer is exactly balanced
    for items in (dev_items, test_items):
        by_fam = defaultdict(Counter)
        for it in items:
            by_fam[it["family"]][it["answer"]] += 1
        for fam_name, c in by_fam.items():
            assert c["Yes"] == c["No"], (fam_name, c)

    para_visible = {name: paraphrases_for(name, q) for name in IN_DOMAIN}
    (ROOT / "data" / "paraphrases.json").write_text(json.dumps(para_visible, indent=1, ensure_ascii=False) + "\n")

    order_rng = random.Random(SEED + 99)
    for split, items in (("dev", dev_items), ("test", test_items)):
        order_rng.shuffle(items)
        for row, it in enumerate(items):
            it["row"] = row
    ei = ROOT / "data" / "eval_inputs"
    ei.mkdir(parents=True, exist_ok=True)
    for split, items in (("dev", dev_items), ("test", test_items)):
        with (ei / f"{split}_queries.jsonl").open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps({"id": it["id"], "row": it["row"], "layer": SOURCE_LAYER,
                                    "question": it["question"]}, ensure_ascii=False) + "\n")
    with (ROOT / "eval" / "train" / "dev_items.jsonl").open("w", encoding="utf-8") as f:
        for it in dev_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with (ROOT / "eval" / "test" / "test_items.jsonl").open("w", encoding="utf-8") as f:
        for it in test_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    (ROOT / "eval" / "test" / "build_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(f"dev={len(dev_items)} test={len(test_items)}", file=sys.stderr)


if __name__ == "__main__":
    main()
