#!/usr/bin/env python3
# invert.py — builds a simple inverted index for the CACM collection
# Name - Maaz Kashif 
#
# What this script does:
#   - reads cacm.all
#   - indexes only Title (.T) + Abstract (.W)
#   - optional stopword removal + Porter stemming
#   - writes two files:
#       * dictionary.tsv  -> term, DF, byte offset, byte length (into postings.bin)
#       * postings.bin    -> one JSON line per term with its postings
#
# 
#    JSON lines are easy to debug by eye
#    offsets make random access simple in the test tool
#
# Example:
#   python invert.py --input cacm.all --dict dictionary.tsv --postings postings.bin \
#       --stopwords stopwords.txt --use-stopwords --use-stemmer

import argparse
import json
import re
from collections import defaultdict

# -----------------------------
# utils
# -----------------------------

def load_stopwords(path):
    """Load a tiny newline-delimited stop list. If file isn't there, that's fine."""
    if not path:
        return set()
    try:
        with open(path, "r", encoding="utf-8") as f:
            return {w.strip().lower() for w in f if w.strip() and not w.startswith("#")}
    except FileNotFoundError:
        # being forgiving here makes running on other machines less brittle
        return set()


class PorterStemmer:
    """Small, assignment-friendly Porter stemmer (readable > optimized)."""
    vowels = "aeiou"

    def _cons(self, word, i):
        ch = word[i]
        if ch in self.vowels: return False
        if ch == 'y': return i == 0 or not self._cons(word, i-1)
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

    def _vowel_in(self, stem):
        return any(ch in self.vowels or (ch == 'y' and i > 0 and self._cons(stem, i-1)) for i, ch in enumerate(stem))

    def _doublec(self, w): 
        return len(w) >= 2 and w[-1] == w[-2] and self._cons(w, len(w)-1)

    def _cvc(self, w):
        if len(w) < 3: return False
        return (self._cons(w,-1) and not self._cons(w,-2) and self._cons(w,-3) and w[-1] not in "wxy")

    def stem(self, w):
        if len(w) <= 2: return w
        word = w

        # 1a
        if word.endswith("sses"): word = word[:-2]
        elif word.endswith("ies"): word = word[:-2]
        elif word.endswith("ss"): pass
        elif word.endswith("s"): word = word[:-1]

        # 1b
        changed = False
        if word.endswith("eed"):
            stem = word[:-3]
            if self._m(stem) > 0: word = stem + "ee"
        elif word.endswith("ed"):
            stem = word[:-2]
            if self._vowel_in(stem): word = stem; changed = True
        elif word.endswith("ing"):
            stem = word[:-4] if word.endswith("ying") else word[:-3]
            if self._vowel_in(stem): word = stem; changed = True

        if changed:
            if word.endswith(("at","bl","iz")): word += "e"
            elif self._doublec(word) and word[-1] not in "lsz": word = word[:-1]
            elif self._m(word) == 1 and self._cvc(word): word += "e"

        # 1c
        if word.endswith("y"):
            stem = word[:-1]
            if self._vowel_in(stem): word = stem + "i"

        # 2
        step2 = {
            "ational":"ate","tional":"tion","enci":"ence","anci":"ance","izer":"ize",
            "abli":"able","alli":"al","entli":"ent","eli":"e","ousli":"ous",
            "ization":"ize","ation":"ate","ator":"ate","alism":"al","iveness":"ive",
            "fulness":"ful","ousness":"ous","aliti":"al","iviti":"ive","biliti":"ble"
        }
        for suf, rep in step2.items():
            if word.endswith(suf):
                stem = word[:-len(suf)]
                if self._m(stem) > 0: word = stem + rep
                break

        # 3
        step3 = {"icate":"ic","ative":"","alize":"al","iciti":"ic","ical":"ic","ful":"","ness":""}
        for suf, rep in step3.items():
            if word.endswith(suf):
                stem = word[:-len(suf)]
                if self._m(stem) > 0: word = stem + rep
                break

        # 4
        step4 = ("al","ance","ence","er","ic","able","ible","ant","ement","ment","ent","ion","ou","ism","ate","iti","ous","ive","ize")
        for suf in step4:
            if word.endswith(suf):
                stem = word[:-len(suf)]
                if suf == "ion" and (not stem or stem[-1] not in "st"):
                    continue
                if self._m(stem) > 1: word = stem
                break

        # 5
        if self._m(word[:-1]) > 1 and word.endswith("e"): word = word[:-1]
        elif self._m(word[:-1]) == 1 and word.endswith("e") and not self._cvc(word[:-1]): word = word[:-1]
        if self._m(word) > 1 and len(word) >= 2 and word[-1] == "l" and word[-2] == "l": word = word[:-1]
        return word


def tokenize(text):
    """Lowercase + split on non-alphanumeric. Super simple on purpose."""
    for tok in re.split(r"[^A-Za-z0-9]+", text.lower()):
        if tok:
            yield tok


def parse_cacm(path):
    """Yield (doc_id, title, abstract, date, authors) from cacm.all."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        doc_id = None
        mode = None
        fields = {"T": [], "W": [], "B": [], "A": []}
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(".I "):
                if doc_id is not None:
                    yield doc_id, " ".join(fields["T"]).strip(), " ".join(fields["W"]).strip(), " ".join(fields["B"]).strip(), " ".join(fields["A"]).strip()
                doc_id = int(line.split()[1])
                fields = {"T": [], "W": [], "B": [], "A": []}
                mode = None
            elif line.startswith(".T"):
                mode = "T"
            elif line.startswith(".W"):
                mode = "W"
            elif line.startswith(".B"):
                mode = "B"
            elif line.startswith(".A"):
                mode = "A"
            elif line.startswith("."):
                mode = None
            else:
                if mode in fields:
                    fields[mode].append(line)
        if doc_id is not None:
            yield doc_id, " ".join(fields["T"]).strip(), " ".join(fields["W"]).strip(), " ".join(fields["B"]).strip(), " ".join(fields["A"]).strip()


# -----------------------------
# indexing
# -----------------------------

def build_index(cacm_path, use_stop, stop_fp, use_stem):
    stop = load_stopwords(stop_fp) if use_stop else set()
    stemmer = PorterStemmer() if use_stem else None

    # term -> doc -> [positions]
    term_postings = defaultdict(lambda: defaultdict(list))
    titles = {}

    for docid, title, abstract, _date, _authors in parse_cacm(cacm_path):
        titles[docid] = title
        pos = 0
        for raw in tokenize((title + " " + abstract).strip()):
            if use_stop and raw in stop:
                continue
            term = stemmer.stem(raw) if stemmer else raw
            pos += 1
            term_postings[term][docid].append(pos)

    return term_postings, titles


def write_outputs(term_postings, dict_path, postings_path):
    """Write dictionary.tsv and postings.bin. Keep it straightforward & debuggable."""
    terms = sorted(term_postings.keys())

    with open(postings_path, "wb") as pf, open(dict_path, "w", encoding="utf-8") as df:
        df.write("term\tdf\toffset\tlength\n")
        for term in terms:
            docs = term_postings[term]
            items = []
            for docid in sorted(docs.keys()):
                positions = docs[docid]
                items.append({"doc": docid, "tf": len(positions), "pos": positions})

            # JSONL keeps this transparent when you open the file
            data = (json.dumps({"term": term, "postings": items}, separators=(",", ":")) + "\n").encode("utf-8")
            offset = pf.tell()
            pf.write(data)
            df.write(f"{term}\t{len(items)}\t{offset}\t{len(data)}\n")


# -----------------------------
# CLI
# -----------------------------

def main():
    p = argparse.ArgumentParser(
        description="Build inverted index for CACM (Title+Abstract only)."
    )
    p.add_argument("--input", required=True, help="Path to cacm.all")
    p.add_argument("--dict", required=True, help="Path to output dictionary.tsv")
    p.add_argument("--postings", required=True, help="Path to output postings.bin")
    p.add_argument("--stopwords", default=None, help="Path to stopwords.txt (optional)")
    g1 = p.add_mutually_exclusive_group()
    g1.add_argument("--use-stopwords", dest="use_stop", action="store_true")
    g1.add_argument("--no-stopwords", dest="use_stop", action="store_false")
    p.set_defaults(use_stop=True)
    g2 = p.add_mutually_exclusive_group()
    g2.add_argument("--use-stemmer", dest="use_stem", action="store_true")
    g2.add_argument("--no-stemmer", dest="use_stem", action="store_false")
    p.set_defaults(use_stem=True)
    args = p.parse_args()

    term_postings, titles = build_index(args.input, args.use_stop, args.stopwords, args.use_stem)
    write_outputs(term_postings, args.dict, args.postings)

    # small sidecars to make the tester friendlier
    with open(args.dict + ".titles.json", "w", encoding="utf-8") as f:
        json.dump(titles, f, ensure_ascii=False)
    with open(args.dict + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {"use_stopwords": args.use_stop, "use_stemmer": args.use_stem, "stopwords_path": args.stopwords, "source": args.input},
            f, ensure_ascii=False, indent=2
        )

    print("Done. Wrote:")
    print(" -", args.dict)
    print(" -", args.postings)


if __name__ == "__main__":
    main()
