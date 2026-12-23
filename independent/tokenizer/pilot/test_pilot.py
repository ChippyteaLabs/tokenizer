from unittest import TestCase

import torch

from .data import END, prepare
from .model import Decoder, generate, pack, teach


class TestPilot(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = prepare()

    def test_inputs(self):
        for key, pin in zip(
            ("train", "facts", "wording"), ("5fdf5ee8", "9280b89e", "638ac4c8")
        ):
            rows, meta = self.data[key]
            self.assertTrue(meta["sha256"].startswith(pin))
            self.assertTrue(all(r[2][-1] == END for r in rows))
            self.assertTrue(
                all(rows[j][2] != rows[j + 1][2] for j in range(0, len(rows), 2))
            )
            self.assertEqual(
                meta["with_references"], len(rows) - (57 if key == "wording" else 0)
            )

    def test_causal(self):
        torch.set_num_threads(2)
        torch.manual_seed(10)
        m = Decoder().eval()
        with torch.no_grad():
            for arm in (0, 1):
                x, l, y = pack(self.data["train"][0][::1600], arm)
                a, pos = teach(x, l, y)
                b, _ = teach(x, l, y.roll(1, 0))
                ref = m(x, l[:, None])
                torch.testing.assert_close(m(a, pos)[:, :1], ref)
                torch.testing.assert_close(m(b, pos)[:, :1], ref)
                self.assertTrue(torch.equal(generate(m, x, l), generate(m, b, l)))
