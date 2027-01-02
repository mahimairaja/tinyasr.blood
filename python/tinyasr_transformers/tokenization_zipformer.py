"""Tokenizer of the Zipformer2 transducer (TinyASR): token ids to text, as TinyASR's text.rs writes it."""

import json
import os
import unicodedata
from collections.abc import Iterable

from transformers import PreTrainedTokenizer

WORD_START = "\u2581"
LQ, RQ = "\u00ab", "\u00bb"
SENTENCE_ENDS = {".", "?", "!", "\u2026", "\u17a4", "\u061f"}
TRAILING = {",", ";", ":", "\u2014", "\u2013", "-", "\u060c", "\u061b"}


def _alnum(c):
    return unicodedata.category(c)[0] in "LN"


def words_of(pieces, ids, skip=(12,)):
    """Pieces to words: a piece starting with U+2581 starts a word, any other sticks to the word before."""
    out = []
    for i in ids:
        if i in skip:
            continue
        p = pieces[i] if i < len(pieces) else ""
        if out and not p.startswith(WORD_START):
            out[-1] += p
        else:
            out.append(p.replace(WORD_START, ""))
    return [w for w in out if w]


def is_end(w):
    """Ends a sentence: . ? ! (and three more) before an optional closing quote."""
    if w and w[-1] in ('"', RQ):
        w = w[:-1]
    return bool(w) and w[-1] in SENTENCE_ENDS


def trim_trail(w):
    while w and w[-1] in TRAILING:
        w = w[:-1]
    return w


def cap(w):
    """The first letter in upper case (not after a digit)."""
    for k, c in enumerate(w):
        if _alnum(c):
            return w[:k] + c.upper() + w[k + 1 :] if c.isalpha() else w
    return w


def balance_quotes(ws):
    """A quote mark before a word opens, after it closes; unmatched marks are dropped."""
    out = []
    for w in ws:
        cs = list(w)
        n, f = len(cs), 0
        while f < n and not _alnum(cs[f]):
            f += 1
        for k in range(f):
            if cs[k] == RQ:
                cs[k] = LQ
        b = n
        while b > 0 and not _alnum(cs[b - 1]):
            b -= 1
        for k in range(b, n):
            if cs[k] == LQ:
                cs[k] = RQ
        out.append(cs)
    opened = []
    for i, cs in enumerate(out):
        t = []
        for c in cs:
            if c == LQ:
                opened.append(i)
                t.append(c)
            elif c == RQ:
                if opened:
                    opened.pop()
                    t.append(c)
            else:
                t.append(c)
        out[i] = t
    for i in opened:
        t = out[i]
        k = len(t)
        while k > 0 and t[k - 1] != LQ:
            k -= 1
        if k > 0:
            out[i] = t[: k - 1] + t[k:]
    return ["".join(cs) for cs in out if cs]


class ZipformerTokenizer(PreTrainedTokenizer):
    """TinyASR's token list (shared tokens, then one block per language). Decoding joins BPE pieces into words;
    `format_pieces` adds TinyASR's capitals, quote balancing and final full stop over the pieces of one input."""

    vocab_files_names = {"vocab_file": "tokens.json"}  # noqa: RUF012 (Transformers declares it a dict)
    model_input_names = ["input_ids"]  # noqa: RUF012 (Transformers declares it a list)

    def __init__(self, vocab_file, eou_token_id=12, **kwargs):
        with open(vocab_file, encoding="utf-8") as f:
            self.pieces = json.load(f)
        self.vocab = {p: i for i, p in enumerate(self.pieces)}
        self.eou_token_id = eou_token_id
        kwargs.setdefault("pad_token", self.pieces[0])
        kwargs.setdefault("unk_token", self.pieces[2])
        super().__init__(**kwargs)

    @property
    def vocab_size(self) -> int:
        return len(self.pieces)

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab)

    def _tokenize(self, text, **kwargs):
        raise NotImplementedError("This tokenizer only decodes: the model writes tokens, it never reads them.")

    def _convert_token_to_id(self, token):
        return self.vocab.get(token, self.vocab.get(self.unk_token))

    def _convert_id_to_token(self, index):
        return self.pieces[index]

    def words(self, ids: Iterable[int]) -> list[str]:
        return words_of(self.pieces, [int(i) for i in ids], skip=(self.eou_token_id,))

    def _decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return " ".join(self.words(token_ids))

    def format_pieces(self, pieces_ids: Iterable[Iterable[int]]) -> str:
        """Text of one input from its pieces' token ids, one line per piece, as TinyASR prints it: a capital after a
        sentence end, quotes balanced, and a full stop at the end of the audio when the model wrote none."""
        lines, ended = [], True
        for ids in pieces_ids:
            ws = self.words(ids)
            if not ws:
                continue
            now_end = is_end(ws[-1])
            if ended:
                ws[0] = cap(ws[0])
            ended = now_end
            lines.append(balance_quotes(ws))
        if lines and lines[-1] and not is_end(lines[-1][-1]):
            lines[-1][-1] = trim_trail(lines[-1][-1]) + "."
        return "\n".join(" ".join(l) for l in lines)

    def save_vocabulary(self, save_directory, filename_prefix=None):
        path = os.path.join(save_directory, (filename_prefix + "-" if filename_prefix else "") + "tokens.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.pieces, f, ensure_ascii=False)
        return (path,)
