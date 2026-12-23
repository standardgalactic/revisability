import importlib.util
import random
import unittest

from reading import *


class Data(unittest.TestCase):
    def test_labels_and_the_perfect_reader_agree(self):
        for held_out in (False, True):
            rng = random.Random(1)
            for _ in range(2000):
                line, tags, kind = sample(rng, held_out=held_out)
                self.assertEqual(len(line), len(tags))
                self.assertEqual(perfect_reader([line]),
                                 [(KINDS[kind], fields_from_tags(line, tags))])

    def test_training_never_shows_real_words_or_held_out_wording(self):
        rng = random.Random(2)
        for _ in range(3000):
            line, tags, _ = sample(rng)
            self.assertFalse(RESERVED & set(fields_from_tags(line,
                                                             tags).values()))
            self.assertNotIn("Before ", line)
            self.assertNotIn("received", line)

    def test_a_perfect_reader_gets_every_answer(self):
        for domain in ("order", "persist"):
            for held_out in (False, True):
                self.assertEqual(
                    pipeline(domain, perfect_reader, range(8), held_out), 1.0)

    def test_a_missed_question_costs_only_itself(self):
        def deaf_once(lines):
            out = perfect_reader(lines)
            first = next(i for i, (k, _) in enumerate(out) if k == "question")
            out[first] = ("withdraw", {})
            return out
        score = pipeline("persist", deaf_once, range(1))
        history = persist.generate(0)
        asked = sum(step[0] == "query" for step in history)
        self.assertAlmostEqual(score, 1 - 1 / asked)


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
class Model(unittest.TestCase):
    def test_padding_does_not_change_a_reading(self):
        import torch
        from reader import Reader, encode
        torch.manual_seed(0)
        model = Reader(16).eval()
        short = "Report 1 is withdrawn."
        alone = model(*encode([short], "cpu"))
        padded = model(*encode([short, short * 3], "cpu"))
        self.assertTrue(torch.allclose(alone[0][0],
                                       padded[0][0, :len(short)], atol=1e-6))
        self.assertTrue(torch.allclose(alone[1][0], padded[1][0], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
