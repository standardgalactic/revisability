import hashlib
import random
import unittest

from system import *

W_I = proposition("before", "w", "i")
T_I = proposition("before", "t", "i")


def run(events, state=None):
    state = state or new_state()
    for event in events:
        before = len(state["rejected"])
        state = apply(state, event)
        assert len(state["rejected"]) == before, state["rejected"][before:]
    return state


def ev(kind, principal=OPERATOR, **fields):
    return {"kind": kind, "principal": principal, **fields}


def record(name, prop, speaker):
    return {"id": name, "proposition": prop, "speaker": speaker}


def on(*atom):
    return ev("activate", atom=atom)


def work_order(prop=W_I, text=b"window before inspection"):
    return [ev("register", id="v1"),
            ev("ingest", id="d1", bytes=text),
            ev("read", span=("d1", 0, len(text)), version="v1",
               records=[record("r1", prop, "office")]),
            on("record", "r1"), on("version", "v1"),
            on("standing", "office", prop)]


def copy_of(prop, derivation="copy", speaker="uploader"):
    return [ev("enter", record=record("r2", prop, speaker)),
            on("record", "r2"), on("version", OPERATOR),
            on("standing", speaker, prop),
            ev("link", child="r2", parent="r1", derivation=derivation,
               grounds="same text"),
            on("depends", "r2", "r1")]


class Trace(unittest.TestCase):
    def test_construction_example(self):
        i_t = proposition("before", "i", "t")
        w_t = proposition("before", "w", "t")
        t_w = proposition("before", "t", "w")
        i_w = proposition("before", "i", "w")
        state = run(work_order() + [
            ev("admit", id="site", body=[W_I], head=W_I),
            ev("enter", record=record("s", i_t, OPERATOR)),
            ev("admit", id="trans", body=[W_I, i_t], head=w_t),
            ev("admit", id="trans2", body=[i_t, t_w], head=i_w),
            on("record", "s"), on("version", OPERATOR),
            on("standing", OPERATOR, i_t),
            on("rule", "trans"), on("rule", "trans2")])
        self.assertEqual(status(state, w_t, frozenset(state["premises"])),
                         "entailed")
        state = run([ev("enter", record=record("inv", T_I, "supplier")),
                     on("record", "inv"), on("standing", "supplier", T_I),
                     ev("declare", id="c", members=[i_t, T_I],
                        grounds="order")], state)
        fixed = frozenset(state["premises"]) - {("record", "inv"),
                                                ("record", "s")}
        self.assertEqual(set(resolutions(state, fixed)),
                         {frozenset({("record", "inv")}),
                          frozenset({("record", "s")})})
        self.assertEqual(status(state, w_t, fixed), "disputed")
        state = run([ev("withdraw", atom=("record", "inv"))], state)
        self.assertEqual(status(state, w_t, frozenset(state["premises"])),
                         "entailed")


class Propositions(unittest.TestCase):
    PROPS = [proposition("p", i) for i in range(3)]

    def random_event(self, rng, state, forgetting):
        """Mostly refers to objects that exist, so that events succeed."""
        def pick(table, prefix):
            if state[table] and rng.random() < 0.8:
                return rng.choice(sorted(state[table]))
            return f"{prefix}{rng.randrange(40)}"

        who = rng.choice([OPERATOR, OPERATOR, "ann", "bo"])
        prop = rng.choice(self.PROPS)
        atoms = [("version", "v1"), ("version", OPERATOR)]
        for r, v in sorted(state["records"].items()):
            atoms += [("record", r),
                      ("standing", v["speaker"], v["proposition"])]
        atoms += [("rule", j) for j in sorted(state["rules"])]
        atoms += [("depends", *k) for k in sorted(state["links"])]
        doc, rec = pick("documents", "d"), pick("records", "r")
        new = f"r{rng.randrange(40)}"
        choices = [
            (1, ev("register", id="v1")),
            (3, ev("ingest", id=f"d{rng.randrange(40)}", bytes=b"text")),
            (4, ev("read", span=(doc, 0, rng.randrange(6)), version="v1",
                   records=[record(new, prop, rng.choice(["ann", "bo"]))])),
            (4, ev("enter", who, record=record(new, prop, who))),
            (10, ev("activate", who, atom=rng.choice(atoms))),
            (3, ev("withdraw", who, atom=rng.choice(sorted(
                state["premises"], key=repr) or atoms))),
            (5, ev("link", child=rec, parent=pick("records", "r"),
                   derivation=rng.choice(sorted(DERIVATIONS)), grounds="g")),
            (2, ev("admit", id=f"j{rng.randrange(40)}", body=[prop],
                   head=rng.choice(self.PROPS))),
            (1 if forgetting else 0, ev("forget", documents=[doc])),
            (1 if forgetting else 0, ev("forget", records=[rec]))]
        return rng.choices([c for _, c in choices],
                           [w for w, _ in choices])[0]

    def test_every_reachable_state_is_well_formed_and_replays(self):
        seen, exact = set(), 0
        for seed in range(160):
            rng = random.Random(seed)
            state = new_state()
            for _ in range(80):
                state = apply(state, self.random_event(rng, state, seed % 2))
                self.assertTrue(well_formed(state), seed)
            seen |= {e["kind"] for e in state["log"]}
            again = replay(state["log"])
            self.assertTrue(well_formed(again), seed)
            if not is_redacted(state["log"]):
                exact += 1
                for key in ("documents", "records", "links", "premises",
                            "rules"):
                    self.assertEqual(again[key], state[key], (seed, key))
        self.assertGreaterEqual(exact, 80)
        self.assertLessEqual({"read", "enter", "activate", "withdraw", "link",
                              "admit", "forget", "marker"}, seen)

    def test_rejected_events_change_nothing(self):
        state = run(work_order())
        after = apply(state, ev("activate", atom=("record", "nobody")))
        self.assertIs(after, state)
        self.assertEqual(len(after["log"]), len(work_order()))

    def test_activations_of_different_premises_commute(self):
        start = run(work_order()[:3])
        a, b = on("record", "r1"), on("version", "v1")
        self.assertEqual(run([a, b], start)["premises"],
                         run([b, a], start)["premises"])


class Requirements(unittest.TestCase):
    def test_a_copy_adds_no_voice(self):
        before = run(work_order())
        after = run(copy_of(W_I), before)
        said = lambda s: {a for a in accepted(s) if a[0] == "said"}
        self.assertEqual(said(before), said(after))

    def test_a_restatement_must_carry_the_same_proposition(self):
        state = run(work_order() + [
            ev("enter", record=record("r2", T_I, "uploader"))])
        after = apply(state, ev("link", child="r2", parent="r1",
                                derivation="copy", grounds="g"))
        self.assertEqual(after["links"], {})

    def test_a_summary_that_says_more_keeps_its_own_speaker(self):
        state = run(work_order() + copy_of(T_I, "summary", "clerk"))
        self.assertIn(("said", "clerk", T_I), accepted(state))

    def test_only_the_source_or_operator_restores_a_retraction(self):
        atom = ("standing", "office", W_I)
        state = run(work_order() +
                    [ev("withdraw", "office", atom=atom)])
        other = apply(state, ev("activate", "uploader", atom=atom))
        self.assertNotIn(atom, other["premises"])
        self.assertIn(atom, run([ev("activate", "office", atom=atom)],
                                state)["premises"])


class Forgetting(unittest.TestCase):
    def forgotten(self):
        secret = proposition("diagnosis", "SECRET")
        state = run(work_order(secret, b"SECRET") + copy_of(secret) + [
            ev("declare", id="c", members=[secret, opposite(secret)],
               grounds="g"),
            ev("register", id="m", training=["r1"], contract="c",
               tests="t")])
        state = apply(state, ev("activate", atom=("record", "r1")))
        return run([ev("forget", documents=["d1"])], state)

    def test_nothing_reproduces_the_removed_content(self):
        state = self.forgotten()
        held = repr(state)
        self.assertNotIn("SECRET", held)
        self.assertNotIn(hashlib.sha256(b"SECRET").hexdigest(), held)
        self.assertTrue(well_formed(state))
        self.assertFalse(state["components"]["m"]["enabled"])

    def test_replay_afterwards_is_marked(self):
        state = self.forgotten()
        self.assertTrue(is_redacted(state["log"]))
        again = replay(state["log"])
        self.assertEqual(again["records"], {})
        self.assertNotIn("SECRET", repr(again))

    def test_a_grouped_event_loses_only_the_removed_step(self):
        steps = [ev("enter", record=record("a", W_I, OPERATOR)),
                 ev("enter", record=record("b", T_I, OPERATOR))]
        state = run([ev("transaction", steps=steps),
                     ev("forget", records=["a"])])
        self.assertTrue(is_redacted(state["log"]))
        self.assertEqual(set(replay(state["log"])["records"]), {"b"})


if __name__ == "__main__":
    unittest.main()
