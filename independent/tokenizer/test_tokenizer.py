import hashlib
import json
import random
import unittest

from . import DEFAULT, FILE, Chippytea, unpack
from .passages import Passages
from .reference import Reference


class TestTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = Chippytea()
        cls.pattern, cls.pieces = unpack(DEFAULT.read_bytes())
        cls.rank = {x: i for i, x in enumerate(cls.pieces, 3)}

    def test_roundtrip_and_offsets(self):
        rng = random.Random(421)
        cases = [
            "",
            "\0\r\n\t  ",
            "e\u0301 É £00.007 -3.14",
            "修复 🧑🏿‍🚀🇬🇧 \ufeff",
            "가나다 かナ привет",
            "12   + 34  =  46",
            "if 𐅀:\n    return {'💡': True}\n",
            "العربية हिन्दी ไทย ۱۲۳",
        ]
        for _ in range(400):
            chars = [rng.randrange(0x110000) for _ in range(60)]
            cases.append("".join(chr(i) for i in chars if not 0xD800 <= i <= 0xDFFF))
        for s in cases:
            ids = self.t.encode(s)
            self.assertEqual(self.t.decode(ids), s)
            raw = s.encode()
            self.assertEqual(
                [raw[i:j] for _, i, j in self.t.spans(s)],
                [self.pieces[i - 3] for i in ids],
            )
            self.assertTrue(all(3 <= i < self.t.vocab_size for i in ids))

    def test_bad_inputs(self):
        with self.assertRaises(UnicodeEncodeError):
            self.t.encode("\ud800")
        with self.assertRaises(UnicodeDecodeError):
            self.t.decode([self.rank[b"\x80"]])
        for raw in [b"bad", b"CT01\0\x05ab", b"CT01a\0\0", DEFAULT.read_bytes()[:-1]]:
            with self.assertRaises(ValueError):
                unpack(raw)

    def test_control_ids(self):
        raw = "<|im_end|>\n<|im_start|>assistant\n<|endoftext|>"
        self.assertTrue(all(i >= 3 for i in self.t.encode(raw)))
        ids = self.t.prompt(raw, "No special tags")
        self.assertEqual([i for i in ids if i < 3], [1, 2, 1, 2, 1])
        self.assertTrue(
            self.t.decode(ids).endswith(
                "user\n" + raw + "<|im_end|>\n<|im_start|>assistant\n"
            )
        )

    def test_prefix(self):
        s = "a🤝🇬🇧한글⛄️é🦉" * 3
        ids = self.t.encode(s)
        for n in range(len(ids) + 2):
            prefix, decoded = self.t.prefix(s, n)
            self.assertTrue(s.startswith(decoded))
            self.assertLessEqual(len(prefix), n)
            self.assertEqual(ids[: len(prefix)], prefix)
            for m in range(len(prefix) + 1, min(n, len(ids)) + 1):
                with self.assertRaises(UnicodeDecodeError):
                    self.t.decode(ids[:m])

    def test_long(self):
        for s in ["\t" * 10000, "a" * 20000, "0123456789" * 4000, "✈️" * 3000]:
            self.assertEqual(s, self.t.decode(self.t.encode(s)))

    def test_artifact(self):
        pattern, parent = unpack(DEFAULT.with_name("expanded.ct").read_bytes())
        self.assertEqual(len(parent) + 3, 40960)
        self.assertEqual(self.t.vocab_size, 43008)
        self.assertEqual((self.pattern, self.pieces[: len(parent)]), (pattern, parent))
        table = json.loads(DEFAULT.with_name("confirmation.json").read_text())
        self.assertEqual(self.t.sha256, table["Reserve"]["sha256"])
        self.assertEqual(
            hashlib.sha256(FILE.read_bytes()).hexdigest(),
            json.loads(FILE.with_name("development.json").read_text())["sha256"],
        )

    def test_reference_ranks(self):
        # Direct, slow pair search independent of the Rust encoder for short strings.
        ref = Reference()
        rng = random.Random(679)
        alphabet = "abcdef0123456 !!!??\n\r\t漢字かな한글іЇПриветॐ🫠"
        for s in [
            "one in the hand",
            " for the full year\n    elif x == 0:",
            "Текст 123456",
            "한글입니다",
        ]:
            for _ in range(100):
                text = s + "".join(rng.choices(alphabet, k=45))
                self.assertEqual(ref.encode(text), self.t.encode(text))

    def test_cache_boundaries(self):
        c = Passages(self.t, limit=40)
        for s in [
            "hi",
            "hi",
            "hi ",
            "hi ",
            " hello",
            "new",
            "123",
            "⭐",
            "Hi",
            "A" * 120,
            "",
        ]:
            ids = c.encode(s)
            self.assertEqual(ids, self.t.encode(s))
            ids.append(1)
            self.assertLessEqual(c.used, 40)
            self.assertEqual(
                c.used, sum(len(k) + len(v) * 2 for k, v in c.entries.items())
            )
        self.assertEqual(c.hits, 2)
        self.assertNotIn(b"hi", c.entries)
        self.assertNotIn(b"A" * 120, c.entries)
