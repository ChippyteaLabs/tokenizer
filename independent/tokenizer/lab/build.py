"""Fit extra byte strings over frozen Reserve IDs. No evaluation files or Qwen ranks."""
import json
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer, models, trainers

from .. import DEFAULT, Chippytea, unpack
from ..corpus import CACHE, sha

HERE = Path(__file__).resolve().parent
ROOT = CACHE / "lab"
URL = "https://raw.githubusercontent.com/"
LANGS = ("ja", "ru", "ko", "zh-hans")
TRAIN = {lang+".json": URL+"microsoft/vscode-loc/08d3d9bcc308ad3acbc578ddbf13a5e0e25567ce/i18n/vscode-language-pack-"+lang+"/translations/main.i18n.json" for lang in LANGS}
TRAIN.update({f"ts{i}": URL+"microsoft/TypeScript/v5.8.3/src/compiler/"+name+".ts" for i,name in enumerate(("checker","parser"),1)})
TRAIN.update({f"go{i}": URL+"golang/go/go1.24.0/src/"+name+".go" for i,name in enumerate(("runtime/proc","encoding/json/encode","fmt/print"),1)})
ARTIFACT = HERE / "static.bin"
SIZE = 55296


def read(name, urls, manifest):
    pin = json.loads((HERE/manifest).read_text())[name]
    path = ROOT/name
    if not path.exists():
        ROOT.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(urls[name],timeout=45) as f:
            raw = f.read()
        if sha(raw)!=pin:
            raise ValueError(f"source changed {name}")
        path.write_bytes(raw)
    raw = path.read_bytes()
    if sha(raw)!=pin:
        raise ValueError(name)
    return raw.decode()


def rows():
    for name in TRAIN:
        data = read(name, TRAIN, "training.json")
        if name.endswith(".json"):
            # Each translated string is independent. Do not learn file keys or metadata.
            yield from dict.fromkeys(s for group in json.loads(data)["contents"].values()
                                    for s in group.values() if isinstance(s,str) and s)
        else:
            yield from data.splitlines(keepends=True)


def build():
    parent = Chippytea()
    _, pieces = unpack(DEFAULT.read_bytes())
    prior = set(pieces)
    # Treat one previous ID as one symbol. Use a private Unicode range for the trainer.
    text = ["".join(chr(0x10000+i) for i in parent.encode(row)) for row in rows()]
    symbols = set("".join(text))
    tok = Tokenizer(models.BPE())
    tok.train_from_iterator(text, trainer=trainers.BpeTrainer(
        vocab_size=len(symbols)+16000, min_frequency=3, max_token_length=10, show_progress=False))
    vocab = tok.get_vocab()
    for key in sorted(vocab,key=vocab.get):
        if len(key)<2:
            continue
        val = b"".join(pieces[ord(c)-0x10000-3] for c in key)
        if len(val)>40 or val in prior:
            continue
        pieces.append(val)
        prior.add(val)
        if len(pieces)==SIZE-3:
            break
    assert len(pieces)==SIZE-3
    raw = b"CT02"+b"".join(bytes([len(x)])+x for x in pieces)
    if ARTIFACT.exists() and raw!=ARTIFACT.read_bytes():
        raise ValueError("different vocabulary")
    ARTIFACT.write_bytes(raw)
    print(len(text),sum(map(len,text)),len(raw),sha(raw))


if __name__=="__main__":
    build()
