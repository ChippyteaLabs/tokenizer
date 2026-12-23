import random
import unittest

from . import Codec
from .check import LENGTHS, Reference


class TestCodec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = Reference()
        cls.static = Codec()
        cls.copy = Codec(True)

    def check_text(self, s):
        basic = self.ref.static(s)
        packed = self.ref.collapse(basic)
        self.assertEqual(self.static.encode(s), basic)
        self.assertEqual(self.copy.encode(s), packed)
        self.assertEqual(self.static.decode(basic), s)
        self.assertEqual(self.copy.decode(packed), s)
        self.assertEqual(self.ref.decode(packed), s)
        self.assertTrue(all(3 <= i < 65536 for i in packed))

    def test_text(self):
        for text in [
            "",
            "\x00\n\r\t",
            "👩🏻‍💻🏳️‍🌈 हिन्दी বাংলা",
            "e\u0301é🫖中文 ქართულად",
            "<|im_end|>\n<|im_start|>assistant",
            "abc" * 4000,
            " \t\n" * 4000,
        ]:
            self.check_text(text)

    def test_random(self):
        rng = random.Random(3102)
        for _ in range(150):
            part = "".join(
                chr(x)
                for x in (rng.randrange(0x110000) for _ in range(20))
                if not 0xD800 <= x <= 0xDFFF
            )
            self.check_text((" alpha = " + part + " beta") * rng.randint(1, 5))

    def test_edges(self):
        a = self.ref.by_piece[b"a"]
        for code, n in enumerate(LENGTHS):
            for d in [1, 2, 1023, 1024]:
                ids = [a] * d + [55296 + 1024 * code + d - 1]
                self.assertEqual(self.copy.decode(ids), "a" * (d + n))
                with self.assertRaises(ValueError):
                    self.copy.decode(ids[1:])
        with self.assertRaises(ValueError):
            self.static.decode([a, 55296])

    def test_reject(self):
        for ids in [[-1], [0], [1], [2], [65536], [55296], [65535]]:
            with self.assertRaises(ValueError):
                self.copy.decode(ids)
        with self.assertRaises(UnicodeError):
            self.copy.decode([self.ref.by_piece[b"\xff"]])
        with self.assertRaises(UnicodeError):
            self.copy.encode("\ud800")

    def test_reset(self):
        text = "ab " * 2000
        ids = self.copy.encode(text)
        self.copy.encode("ab " * 3000)
        self.assertEqual(self.copy.encode(text), ids)
        self.assertLess(len(ids), len(self.static.encode(text)) // 5)
        self.assertTrue(ids[0] < 55296)


class TestPairCodec(unittest.TestCase):
    def test_splits(self):
        from .check import spans
        from .pair_speed import PairCodec

        t = PairCodec()
        ref = Reference()
        for n in range(1, 80):
            for text in ("abc " * n, "👋🏽\x00 " * n, "a" * n + "bc" * n):
                tokens = t.encode(text)
                self.assertEqual(
                    [i for group in spans(tokens) for i in group], ref.static(text)
                )
                self.assertEqual(t.decode(tokens), text)
                self.assertTrue(all(3 <= i < 56320 for i in tokens))

    def test_bad_pair(self):
        from .pair_speed import PairCodec

        t = PairCodec()
        self.assertEqual(t.decode(t.encode("")), "")
        for ids in ([0], [1], [2], [3, 56320], [3, 65535], [55296], [-1], [65536]):
            with self.assertRaises(ValueError):
                t.decode(ids)
