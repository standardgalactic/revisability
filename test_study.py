import random
import re
import unittest

import study
import wording
from reading import KINDS, fields_from_tags, sample


def words(forms):
    text = " ".join(re.sub(r"\{\w+\}", " ", f) for f in forms)
    return set(re.findall(r"[a-z]+", text.lower()))


class Wording(unittest.TestCase):
    def test_no_form_appears_twice(self):
        for domain in study.DOMAINS:
            forms = [f for g in study.GROUPS.values() for f in g[domain]]
            self.assertEqual(len(forms), len(set(forms)))

    def test_rearranged_forms_use_only_pool_words(self):
        for domain in study.DOMAINS:
            self.assertLessEqual(words(wording.REARRANGED[domain]),
                                 words(wording.POOL[domain]))

    def test_every_unseen_form_has_a_word_no_pool_form_has(self):
        known = words(wording.POOL["order"] + wording.POOL["persist"])
        for domain in study.DOMAINS:
            for form in wording.UNSEEN[domain]:
                self.assertTrue(words([form]) - known, form)

    def test_smaller_runs_are_contained_in_larger_and_are_mixed(self):
        for domain in study.DOMAINS:
            for seed in range(20):
                most = study.chosen(domain, 25, seed)
                for n in study.COUNTS:
                    self.assertEqual(study.chosen(domain, n, seed), most[:n])
                ways = {study.earlier_slot_first(
                    domain, study.MODULES[domain].TEMPLATES[name])
                    for name in most[:2]}
                self.assertEqual(ways, {True, False})

    def test_the_exact_reader_agrees_with_every_label(self):
        rng = random.Random(1)
        for domain in study.DOMAINS:
            for name in study.all_forms(domain):
                rows = study.table(domain, [name])
                for _ in range(20):
                    line, tags, kind = sample(rng, table=rows,
                                              kinds=("report",))
                    self.assertEqual(study.exact_reader([line]), [
                        (KINDS[kind], fields_from_tags(line, tags))], line)

    def test_the_exact_reader_gets_every_answer_in_every_group(self):
        trained = {d: study.chosen(d, 25, 0) for d in study.DOMAINS}
        for key, value in study.evaluate(study.exact_reader, trained,
                                         histories=4).items():
            self.assertEqual(value, {"sentences": 1.0, "answers": 1.0}, key)


if __name__ == "__main__":
    unittest.main()
