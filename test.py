#!/usr/bin/env python3
# test.py — lookup for a single term using the inverted index
# Name - Maaz Kashif 
#
# How I use it:
#   python test.py --dict dictionary.tsv --postings postings.bin --cacm cacm.all \
#                  [--use-stopwords | --no-stopwords] [--stopwords stopwords.txt] \
#                  [--use-stemmer | --no-stemmer]
#
import argparse, json, time, re

# -----------------------------
# tiny utilities
# -----------------------------

def load_dict(dict_path):
    """Read dictionary.tsv → { term: (df, byte_offset, byte_length) }."""
    table = {}
    with open(dict_path, "r", encoding="utf-8") as f:
        _ = next(f, None)  # skip header row
        for line in f:
            term, df, off, length = line.rstrip("\n").split("\t")
            table[term] = (int(df), int(off), int(length))
    return table


def read_postings(postings_path, offset, length):
    """Seek directly into postings.bin and read just one term's JSON line."""
    with open(postings_path, "rb") as f:
        f.seek(offset)
        data = f.read(length)
    obj = json.loads(data.decode("utf-8"))
    return obj["postings"]


def tokenize(text):
    """Lowercase + split on non-alphanumerics; yields simple a–z0–9 tokens."""
    for tok in re.split(r"[^A-Za-z0-9]+", text.lower()):
        if tok:
            yield tok


# Same minimal Porter stemmer as in invert.py (duplicated on purpose
# so this file runs by itself without imports).
class PorterStemmer:
    def __init__(self):
        self.vowels = "aeiou"

    def _cons(self, word, i):
        ch = word[i]
        if ch in self.vowels:
            return False
        if ch == 'y':
            return i == 0 or not self._cons(word, i-1)
        return True

    def _m(self, word):
        m = 0; i = 0; L = len(word)
        while i < L and self._cons(word, i): i += 1
        while i < L:
            while i < L and not self._cons(word, i): i += 1
            j = i
            while i < L and self._cons(word, i): i += 1
            if i > j: m += 1
        return m

    def _vowel_in_stem(self, stem):
        return any(ch in self.vowels or (ch=='y' and i>0 and self._cons(stem, i-1)) for i,ch in enumerate(stem))

    def _doublec(self, word):
        return len(word) >= 2 and word[-1]==word[-2] and self._cons(word, len(word)-1)

    def _cvc(self, word):
        if len(word) < 3: return False
        return (self._cons(word,-1) and not self._cons(word,-2) and self._cons(word,-3) and word[-1] not in "wxy")

    def stem(self, w):
        if len(w) <= 2: return w
        word = w
        # 1a
        if word.endswith("sses"): word = word[:-2]
        elif word.endswith("ies"): word = word[:-2]
        elif word.endswith("ss"): pass
        elif word.endswith("s"): word = word[:-1]
        # 1b
        flag=False
        if word.endswith("eed"):
            stem = word[:-3]
            if self._m(stem) > 0: word = stem + "ee"
        elif word.endswith("ed"):
            stem = word[:-2]
            if self._vowel_in_stem(stem): word = stem; flag=True
        elif word.endswith("ing"):
            stem = word[:-4] if word.endswith("ying") else word[:-3]
            if self._vowel_in_stem(stem): word = stem; flag=True
        if flag:
            if word.endswith(("at","bl","iz")): word += "e"
            elif self._doublec(word) and word[-1] not in "lsz": word = word[:-1]
            elif self._m(word) == 1 and self._cvc(word): word += "e"
        # 1c
        if word.endswith("y"):
            stem = word[:-1]
            if self._vowel_in_stem(stem): word = stem + "i"
        # 2
        step2 = {
            "ational":"ate","tional":"tion","enci":"ence","anci":"ance","izer":"ize",
            "abli":"able","alli":"al","entli":"ent","eli":"e","ousli":"ous",
            "ization":"ize","ation":"ate","ator":"ate","alism":"al","iveness":"ive",
            "fulness":"ful","ousness":"ous","aliti":"al","iviti":"ive","biliti":"ble"
        }
        for suf,rep in step2.items():
            if word.endswith(suf):
                stem = word[:-len(suf)]
                if self._m(stem) > 0: word = stem + rep
                break
        # 3
        step3 = {"icate":"ic","ative":"","alize":"al","iciti":"ic","ical":"ic","ful":"","ness":""}
        for suf,rep in step3.items():
            if word.endswith(suf):
                stem = word[:-len(suf)]
                if self._m(stem) > 0: word = stem + rep
                break
        # 4
        step4 = ("al","ance","ence","er","ic","able","ible","ant","ement","ment","ent","ion","ou","ism","ate","iti","ous","ive","ize")
        for suf in step4:
            if word.endswith(suf):
                stem = word[:-len(suf)]
                if suf=="ion":
                    if stem and stem[-1] not in "st":
                        continue
                if self._m(stem) > 1: word = stem
                break
        # 5
        if self._m(word[:-1]) > 1 and word.endswith("e"): word = word[:-1]
        elif self._m(word[:-1]) == 1 and word.endswith("e") and not self._cvc(word[:-1]): word = word[:-1]
        if self._m(word) > 1 and len(word)>=2 and word[-1]=="l" and word[-2]=="l": word = word[:-1]
        return word


def load_stopwords(path):
    """Open a stoplist if given; otherwise return an empty set (more forgiving)."""
    if not path: return set()
    try:
        with open(path, "r", encoding="utf-8") as f:
            return set(w.strip().lower() for w in f if w.strip() and not w.startswith("#"))
    except FileNotFoundError:
        return set()


def parse_cacm(path):
    """Yield (docid, title, abstract) for summaries. Only .T and .W needed here."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        doc_id = None
        mode = None
        fields = {"T": [], "W": []}
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(".I "):
                if doc_id is not None:
                    yield doc_id, " ".join(fields["T"]).strip(), " ".join(fields["W"]).strip()
                doc_id = int(line.split()[1])
                fields = {"T": [], "W": []}
                mode = None
            elif line.startswith(".T"):
                mode = "T"
            elif line.startswith(".W"):
                mode = "W"
            elif line.startswith("."):
                mode = None
            else:
                if mode in fields:
                    fields[mode].append(line)
        if doc_id is not None:
            yield doc_id, " ".join(fields["T"]).strip(), " ".join(fields["W"]).strip()


def build_doc_tokens(cacm_path, use_stop, stop_fp, use_stem):
    """Tokenize (and maybe stopword/remove & stem) each doc's Title+Abstract."""
    stop = load_stopwords(stop_fp) if use_stop else set()
    stemmer = PorterStemmer() if use_stem else None
    titles, doc_tokens = {}, {}
    for docid, title, abst in parse_cacm(cacm_path):
        titles[docid] = title
        toks = []
        for raw in tokenize((title + " " + abst).strip()):
            if use_stop and raw in stop:
                continue
            toks.append(stemmer.stem(raw) if stemmer else raw)
        doc_tokens[docid] = toks
    return titles, doc_tokens


def make_summary(tokens, match_pos, window=10, highlight=True):
    """Build a small context window (10 tokens on each side). match_pos is 1-based."""
    i = match_pos - 1
    start = max(0, i - window)
    end = min(len(tokens), i + window + 1)
    context = tokens[start:end]
    if highlight and 0 <= (i - start) < len(context):
        context[i - start] = f"[{context[i - start]}]"
    return " ".join(context)


# -----------------------------
# main interactive loop
# -----------------------------
def main():
    ap = argparse.ArgumentParser(description="Interactive probe for a single term.")
    ap.add_argument("--dict", required=True, help="Path to dictionary.tsv")
    ap.add_argument("--postings", required=True, help="Path to postings.bin")
    ap.add_argument("--cacm", required=True, help="Path to cacm.all (for titles/summaries)")
    ap.add_argument("--stopwords", default=None, help="Path to stopwords.txt (optional)")
    g1 = ap.add_mutually_exclusive_group()
    g1.add_argument("--use-stopwords", dest="use_stop", action="store_true")
    g1.add_argument("--no-stopwords", dest="use_stop", action="store_false")
    ap.set_defaults(use_stop=True)
    g2 = ap.add_mutually_exclusive_group()
    g2.add_argument("--use-stemmer", dest="use_stem", action="store_true")
    g2.add_argument("--no-stemmer", dest="use_stem", action="store_false")
    ap.set_defaults(use_stem=True)
    args = ap.parse_args()

    table = load_dict(args.dict)
    titles, doc_tokens = build_doc_tokens(args.cacm, args.use_stop, args.stopwords, args.use_stem)

    stemmer = PorterStemmer() if args.use_stem else None
    stop = load_stopwords(args.stopwords) if args.use_stop else set()

    latencies = []
    print("Enter a single term to look up (type ZZEND to quit):")

    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if q == "ZZEND":
            break

        t0 = time.time()
        raw = q.lower()
        if args.use_stop and raw in stop:
            norm = None   # if you stopword it, treat as not found
        else:
            norm = stemmer.stem(raw) if stemmer else raw

        if not norm or norm not in table:
            print(f"'{q}' not found. DF=0.")
            t1 = time.time(); latencies.append(t1 - t0)
            print(f"Latency: {(t1 - t0) * 1000:.2f} ms\n")
            continue

        df, off, length = table[norm]
        postings = read_postings(args.postings, off, length)

        print(f"Term: {q}  (normalized: {norm})")
        print(f"Document Frequency (DF): {df}")

        for p in postings:
            docid = p["doc"]; tf = p["tf"]; positions = p["pos"]
            title = titles.get(docid) or titles.get(str(docid)) or ""
            summary = make_summary(doc_tokens[docid], positions[0], window=10, highlight=True)

            print(f"- Doc {docid} | Title: {title}")
            print(f"  TF: {tf} | Positions: {positions}")
            print(f"  Summary: ... {summary} ...")

        t1 = time.time()
        latencies.append(t1 - t0)
        print(f"Latency: {(t1 - t0) * 1000:.2f} ms\n")

    if latencies:
        avg = sum(latencies) / len(latencies)
        print(f"Average latency over {len(latencies)} queries: {avg * 1000:.2f} ms")
    else:
        print("No queries run.")


if __name__ == "__main__":
    main()
