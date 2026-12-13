"""The catalog of methods, the registry and the public names must agree with the code."""
from __future__ import annotations

import copy
import importlib
import pickle
import re
import unittest

from _helpers import TestCase, batch, mlp, nn, torch, tr

STATUSES = ("implemented", "partial", "native", "planned")


def resolve(path: str):
    """Import the longest module prefix of a dotted path and walk the rest as attributes."""
    parts = path.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            target = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:]:
            target = getattr(target, name)
        return target
    raise ImportError(path)


def recipes():
    """How to build the registered classes that need arguments."""
    model = mlp()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    return {
        "fixed_gate": lambda cls: cls(0.5),
        "cddr": lambda cls: cls(tr.Dropout(0.1)),
        "drop_gnn": lambda cls: cls(nn.Identity(), 2, 0.1),
        "embedding_dropout": lambda cls: cls(nn.Embedding(10, 4)),
        "fast_dropout": lambda cls: cls(6, 4),
        "friendly_sam": lambda cls: cls(optimizer),
        "gradient_noise": lambda cls: cls(model),
        "gsam": lambda cls: cls(optimizer),
        "information_dropout": lambda cls: cls(nn.Linear(6, 6)),
        "l2_sp": lambda cls: cls(model, 0.1),
        "manifold_mixup": lambda cls: cls(model),
        "max_norm": lambda cls: cls(model),
        "mean_teacher": lambda cls: cls(model),
        "multi_sample_dropout": lambda cls: cls(nn.Linear(6, 3)),
        "parseval": lambda cls: cls(model),
        "prechelt_stopping": lambda cls: cls("GL", 5.0),
        "recurrent_dropout": lambda cls: cls(6, 4),
        "sam": lambda cls: cls(optimizer),
        "spectral_dropout": lambda cls: cls(retain=0.5),
        "spectral_norm_penalty": lambda cls: cls(model),
        "spectral_projection": lambda cls: cls(model),
        "temporal_ensemble": lambda cls: cls(10, 3),
        "variational_rnn": lambda cls: cls(nn.LSTMCell(6, 4)),
        "vat": lambda cls: cls(1.0),
        "weight_drop": lambda cls: cls(nn.LSTM(6, 4)),
        "zoneout": lambda cls: cls(nn.LSTMCell(6, 4)),
    }


class TestCatalog(TestCase):
    def test_the_survey_is_complete(self):
        survey = tr.catalog(survey=True)
        self.assertEqual(tr._catalog.SURVEY_SIZE, 80)
        self.assertEqual([c.number for c in survey], [n for n in range(1, 81) if n != 26])
        self.assertTrue(all(c.survey for c in survey))
        groups = [c.group for c in survey]
        self.assertEqual(groups, sorted(groups, key=tr._catalog.GROUPS.index))          # grouped in order
        self.assertEqual(set(groups), set(tr._catalog.GROUPS))
        self.assertEqual(sum(len(tr.catalog(status=s, survey=True)) for s in STATUSES), 79)

    def test_the_additions(self):
        survey, added = tr.catalog(survey=True), tr.catalog(survey=False)
        self.assertGreaterEqual(len(added), 35)
        self.assertEqual([c.number for c in added], list(range(81, 81 + len(added))))
        self.assertFalse(any(c.survey for c in added))
        groups = [c.group for c in added]
        self.assertEqual(groups, sorted(groups, key=tr._catalog.GROUPS.index))
        self.assertEqual(tr.catalog(), survey + added)
        names = [c.name for c in tr.catalog()]
        self.assertEqual(len(names), len(set(names)))

    def test_every_entry_is_well_formed(self):
        for entry in tr.catalog():
            with self.subTest(entry=entry.name):
                self.assertIn(entry.status, STATUSES)
                self.assertIn(entry.group, tr._catalog.GROUPS)
                self.assertIsInstance(entry.checked, bool)
                self.assertFalse(entry.note.endswith("."))                       # a cell of a table, no full stop
                self.assertNotIn("|", entry.note)                                # notes are cells of a table
                lowered = entry.note.lower()
                self.assertNotIn("reproduced", lowered)
                self.assertNotIn("verified", lowered)

    def test_every_api_exists(self):
        for entry in tr.catalog():
            with self.subTest(entry=entry.name):
                if entry.status in ("implemented", "partial"):
                    self.assertTrue(entry.api, "an available method must say where it is")
                    self.assertIsNotNone(resolve("torchregularizer." + entry.api))
                elif entry.status == "native":
                    self.assertTrue(entry.api.startswith(("torch.", "torchvision.")))
                    if entry.api.startswith("torchvision."):
                        try:
                            importlib.import_module("torchvision")
                        except ImportError:
                            self.skipTest("torchvision is not installed")
                    self.assertIsNotNone(resolve(entry.api))
                else:
                    self.assertEqual(entry.api, "")

    def test_entries_that_are_not_fully_included_are_described(self):
        for entry in tr.catalog():
            if entry.status in ("planned", "partial"):
                self.assertGreater(len(entry.note), 60, entry.name)
        planned = {entry.name for entry in tr.catalog(status="planned")}
        self.assertEqual(planned, {"AutoDropout", "Adaptive DropConnect", "Spectral Adaptive Dropout", "DropGraph",
                                   "Skipout", "GridMask"})
        partial = {entry.name for entry in tr.catalog(status="partial")}
        self.assertEqual(partial, {"Standout", "Kernel-based regularization", "Parseval networks"})

    def test_unconfirmed_entries_are_not_offered(self):
        unconfirmed = [entry for entry in tr.catalog() if not entry.checked]
        self.assertEqual([entry.name for entry in unconfirmed], ["Adaptive DropConnect"])
        for entry in unconfirmed:
            self.assertEqual(entry.status, "planned", entry.name)

    def test_every_card_is_in_the_catalog(self):
        text = " ".join(f"{entry.api} {entry.note}" for entry in tr.catalog())
        for card in tr.method_table():
            if card.name in ("no_drop", "fixed_gate"):                           # building blocks, not methods
                continue
            self.assertRegex(text, rf"\b{tr.get(card.name).__name__}\b", card.name)

    def test_entries_that_point_to_each_other(self):
        by_number = {entry.number: entry for entry in tr.catalog()}
        self.assertEqual(by_number[92].api, "penalties.SpectralNormPenalty")
        self.assertEqual(by_number[93].api, "penalties.SpectralProjection")
        self.assertEqual(by_number[94].api, "penalties.OrthogonalityPenalty")
        self.assertEqual(by_number[95].api, "penalties.BigGANOrthogonality")
        for entry in tr.catalog():
            for match in re.finditer(r"entr(?:y|ies) (\d+)(?: and (\d+))?", entry.note):
                for number in match.groups():
                    if number is not None:
                        self.assertIn(int(number), by_number, entry.name)
        self.assertIn("entries 92 and 93", by_number[57].note)
        self.assertIn("entries 94 and 95", by_number[58].note)
        self.assertIn("entry 93", by_number[61].note)

    def test_filters(self):
        self.assertTrue(all(c.status == "planned" for c in tr.catalog(status="planned")))
        self.assertEqual([c.number for c in tr.catalog(group="adaptive", survey=True)], list(range(11, 26)))
        self.assertEqual([c.name for c in tr.catalog(group="adaptive", survey=False)],
                         ["Information Dropout", "Evolutional Dropout", "Nested Dropout", "Free gate"])
        self.assertEqual(len(tr.catalog(group="adaptive")), 19)
        self.assertEqual(tr.catalog(group="no such group"), [])
        self.assertEqual(tr.catalog(status="native", survey=False)[0].api, "torch.optim.swa_utils.AveragedModel")
        self.assertEqual(tr.catalog()[24].name, "Adaptive Conditional Dropout")
        self.assertEqual(tr.catalog()[24].as_dict()["api"], "schedulers.LossDrivenRate")
        self.assertIs(tr.catalog()[24].as_dict()["survey"], True)
        self.assertNotIn(26, [c.number for c in tr.catalog()])
        self.assertIs(tr.Candidate, tr._catalog.Candidate)


class TestPublicNames(TestCase):
    def test_all_names_exist(self):
        for name in tr.__all__:
            with self.subTest(name=name):
                self.assertTrue(hasattr(tr, name))
        self.assertEqual(len(tr.__all__), len(set(tr.__all__)))
        for package in (tr.core, tr.stochastic, tr.adaptive, tr.structured, tr.transformer, tr.recurrent, tr.graph,
                        tr.data, tr.schedulers, tr.penalties, tr.losses, tr.optim, tr.analysis):
            for name in package.__all__:
                with self.subTest(package=package.__name__, name=name):
                    self.assertTrue(hasattr(package, name))
            self.assertEqual(len(package.__all__), len(set(package.__all__)))

    def test_version(self):
        self.assertRegex(tr.__version__, r"^\d+\.\d+\.\d+$")

    def test_registry_matches_the_cards(self):
        names = tr.available()
        self.assertEqual(names, sorted(names))
        self.assertGreaterEqual(len(names), 90)
        table = tr.method_table()
        self.assertEqual(sorted(card.name for card in table), names)
        self.assertEqual([card.name for card in tr.method_table("adaptive")][-1], "gaussian_variational_dropout")
        self.assertEqual({card.family for card in tr.method_table("loss")}, {"loss"})
        families = [card.family for card in table]
        self.assertEqual(families.index("adaptive"), families.count("stochastic"))      # ordered by family
        self.assertEqual(set(families), set(tr.core.FAMILY_ORDER))
        ranks = [tr.core.FAMILY_ORDER.index(family) for family in families]
        self.assertEqual(ranks, sorted(ranks))
        for name in names:
            with self.subTest(name=name):
                card = tr.info(name)
                self.assertIn(card.status, tr.core.STATUS)
                self.assertTrue(card.title)
                self.assertTrue(card.source)
                self.assertTrue(card.family)
                self.assertIs(tr.info(name), tr.info(name.upper()))

    def test_every_registered_method_can_be_made(self):
        build = recipes()
        for name in tr.available():
            with self.subTest(name=name):
                cls = tr.get(name)
                self.assertIsInstance(cls, type)
                made = build[name](cls) if name in build else cls()
                self.assertIsInstance(made, cls)
                self.assertIs(type(made).info, tr.info(name))
                if issubclass(cls, tr.MaskGenerator):
                    layer = tr.MaskedLinear(6, 4, mask=made).train()
                    self.assertEqual(tuple(layer(torch.randn(3, 6)).shape), (3, 4))
                    layer.eval()
                    self.assertClose(layer(torch.ones(2, 6)), layer(torch.ones(2, 6)))
        self.assertTrue(set(build) <= set(tr.available()))                       # no recipe for a missing name

    def test_every_registered_class_has_a_public_name(self):
        holders = (tr, tr.stochastic, tr.adaptive, tr.structured, tr.transformer, tr.recurrent, tr.graph, tr.data,
                   tr.schedulers, tr.penalties, tr.losses, tr.optim)
        for name in tr.available():
            cls = tr.get(name)
            self.assertTrue(any(getattr(holder, cls.__name__, None) is cls for holder in holders), name)

    def test_families(self):
        families = {tr.info(name).family for name in tr.available()}
        for family in families:
            self.assertEqual(tr.available(family), [n for n in tr.available() if tr.info(n).family == family])
        self.assertIn("adaptive", families)
        self.assertIn("free_gate", tr.available("adaptive"))
        self.assertEqual(tr.available("graph"), ["drop_edge", "drop_gnn", "drop_message", "drop_node"])


class TestEveryMethod(TestCase):
    """Properties that hold for every registered class, whatever the method does."""

    MASK_FAMILIES = ("stochastic", "adaptive", "structured", "transformer")
    #: forward() needs more than the input of a layer, or what it does is not a mask on the input of a layer
    NOT_A_GATE = {"adversarial_dropout", "drop_key", "explicit_dropout", "fast_dropout", "layer_drop",
                  "shake_shake", "swapout"}
    #: masks for feature maps or sequences, which a fully connected layer does not have
    OTHER_RANK = {"drop_block", "locked_dropout", "patch_dropout", "spatial_dropout"}

    @staticmethod
    def build(name):
        made = recipes()
        return made[name](tr.get(name)) if name in made else tr.get(name)()

    def test_it_can_be_printed_copied_and_pickled(self):
        for name in tr.available():
            with self.subTest(name=name):
                made = self.build(name)
                self.assertIn(type(made).__name__, repr(made))
                clone = copy.deepcopy(made)
                self.assertIs(type(clone), type(made))
                self.assertIs(type(pickle.loads(pickle.dumps(made))), type(made))
                if isinstance(made, nn.Module):
                    clone.load_state_dict(made.state_dict())

    def test_as_the_gate_of_a_layer(self):
        """A mask either works as the gate of a linear layer, in both precisions, or is refused when it is attached."""
        seen = set()
        for name in tr.available():
            cls = tr.get(name)
            if cls.info.family not in self.MASK_FAMILIES or not issubclass(cls, nn.Module):
                continue
            seen.add(name)
            with self.subTest(name=name):
                if name in self.NOT_A_GATE:
                    with self.assertRaisesRegex(TypeError, "cannot be the gate of a layer"):
                        tr.convert(mlp(), self.build(name))
                    continue
                if name in self.OTHER_RANK:
                    continue
                for dtype in (torch.float32, torch.float64):
                    gate = self.build(name)
                    if name == "information_dropout":                    # its network must fit every layer
                        def gate(_, layer):
                            return tr.InformationDropout(nn.Linear(layer.in_features, layer.in_features))
                    model = tr.convert(mlp(), gate).to(dtype)
                    x, y = batch()
                    x = x.to(dtype)
                    for mode in ("train", "eval"):
                        getattr(model, mode)()
                        out = model(x)
                        self.assertEqual(out.dtype, dtype, mode)
                        self.assertTrue(torch.isfinite(out).all(), mode)
                        loss = nn.functional.cross_entropy(out, y) + tr.penalty(model)
                        self.assertTrue(torch.isfinite(loss), mode)
                        if mode == "train":
                            loss.backward()
                            copy.deepcopy(model)                         # nothing of the graph of the step is kept
                            pickle.loads(pickle.dumps(model))
        self.assertTrue(self.NOT_A_GATE | self.OTHER_RANK <= seen)
        self.assertGreaterEqual(len(seen - self.NOT_A_GATE - self.OTHER_RANK), 30)


if __name__ == "__main__":
    unittest.main()
