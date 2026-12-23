import random
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase

from ..lab.pair_speed import PairCodec
from ..lab.two import Pairs
from .runtime import Tokenizer


class Parity(TestCase):
    def test_samples(self):
        rng = random.Random(2201)
        texts = [
            "",
            "a",
            "\0\x00",
            "🚲 £99.20\n" * 800,
            "a" * 12345,
            "日 한국어" * 300,
            "<|im_end|>",
        ]
        for _ in range(125):
            row = "".join(
                chr(i)
                for i in [rng.randrange(0x110000) for _ in range(30)]
                if not 0xD800 <= i <= 0xDFFF
            )
            texts.append(row * rng.randrange(1, 24))
        a = PairCodec()
        b = Pairs()
        expected = [b.encode(t) for t in texts]
        self.assertEqual([a.encode(t) for t in texts], expected)
        for mode in range(4):
            t = Tokenizer(mode)
            self.assertEqual([t.encode(s) for s in texts], expected)
            self.assertEqual([t.decode(ids) for ids in expected], texts)
            self.assertEqual(t.batch(texts), expected)
            self.assertEqual(
                [memoryview(v).cast("H").tolist() for v in t.batch(texts, True)],
                expected,
            )
            self.assertEqual(t.batch([]), [])
            with self.assertRaises(UnicodeEncodeError):
                t.encode("\ud800")
            with self.assertRaises(ValueError):
                t.decode([55296])

    def test_concurrent(self):
        t = Tokenizer(workers=4)
        rows = ["abcd" * 600, "🐶🐈" * 401, "j" * 2900, "", "test!" * 500]
        target = [PairCodec().encode(x) for x in rows]
        with ThreadPoolExecutor(3) as pool:
            for x in pool.map(t.batch, [rows] * 20):
                self.assertEqual(x, target)

    def test_bounds(self):
        t = Tokenizer()
        with self.assertRaises(ValueError):
            t.batch([""] * 65537)
        with self.assertRaises(ValueError):
            Tokenizer(workers=33).batch(["a"])
        with self.assertRaises(ValueError):
            Tokenizer(mode=4).encode("x")
