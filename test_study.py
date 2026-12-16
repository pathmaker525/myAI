"""Use local fixtures so the study tests never need a network or API key."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

import relevance
import sources
import study
from sources import Document


def fixtures():
    """Distinct topics make the title-to-passage relationship unambiguous."""
    return [Document("Fixture", f"https://example.org/{i}", f"subject{i}",
                     f"Notes on subject{i}. " * 7) for i in range(40)]


class StudyTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "notes.sqlite3"
        self.db = study.connect(self.path)
        self.addCleanup(self.db.close)

    def test_learn_persist_and_offline(self):
        docs = fixtures()
        changed, _ = study.ingest(self.db, docs)
        self.assertEqual(changed, len(docs))
        version, weights = study.current(self.db)
        self.assertEqual(version, 1)
        self.assertNotEqual(weights, relevance.INITIAL)
        # A second process can use the same library without any network.
        reopened = study.connect(self.path)
        self.addCleanup(reopened.close)
        self.assertEqual(study.current(reopened), (version, weights))
        with patch("study.collect") as fetch, redirect_stdout(io.StringIO()):
            hits = study.study(reopened, "subject9", offline=True)
            fetch.assert_not_called()
        self.assertEqual(hits[0][1], docs[9])

    def test_repeated_and_revised_material(self):
        docs = fixtures()
        study.ingest(self.db, docs)
        duplicate = Document("Other", "https://example.net", docs[0].title, docs[0].body)
        with patch("study.improve") as train:
            self.assertEqual(study.ingest(self.db, docs + [duplicate])[0], 0)
            train.assert_not_called()
        revised = Document("Fixture", docs[0].url, docs[0].title, docs[0].body + "Revised.")
        self.assertEqual(study.ingest(self.db, [revised])[0], 1)
        self.assertIn(revised, study.library(self.db))
        self.assertEqual(len(study.library(self.db)), len(docs))

    def test_reject_worse_candidate(self):
        # Fitting the training examples more strongly would increase the
        # loss on every opposed validation example. Preserve the old weights.
        positive = (1., 0., 0., 0.)
        negative = (-1., 0., 0., 0.)
        with patch("relevance.examples", return_value=([positive] * 8, [negative] * 3)):
            study.ingest(self.db, fixtures())
        self.assertEqual(study.current(self.db), (0, relevance.INITIAL))
        self.assertTrue(study.library(self.db))

    def test_transaction_rolls_back_after_training_error(self):
        with patch("study.improve", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            study.ingest(self.db, fixtures())
        self.assertEqual(study.library(self.db), [])

    def test_provider_failure_and_explicit_search(self):
        # With an explicit public query no part of the task needs to leave.
        sent = []

        def working(query):
            sent.append(query)
            return fixtures()[:1]

        def busy(query):
            raise HTTPError("https://example.org", 429, "busy", {}, None)

        output = io.StringIO()
        with redirect_stdout(output):
            hits = study.study(self.db, "private task", query="subject0",
                               providers={"Busy": busy, "Working": working})
        self.assertEqual(sent, ["subject0"])
        self.assertEqual(len(hits), 1)
        self.assertIn("HTTP 429", output.getvalue())
        self.assertNotIn("private task", output.getvalue())
        self.assertEqual(study.current(self.db)[0], 0)

    def test_scheduled_refresh_is_bounded(self):
        options = SimpleNamespace(task="subject3", query=None, offline=False,
                                  limit=4, every=15, cycles=2)
        with patch("study.collect", return_value=(fixtures(), [])) as collect, \
                patch("study.time.sleep") as sleep, redirect_stdout(io.StringIO()):
            self.assertEqual(study.run(self.db, options), 0)
        self.assertEqual(collect.call_count, 2)
        sleep.assert_called_once_with(900)
        self.assertEqual(study.current(self.db)[0], 1)

    def test_source_parsing(self):
        responses = [
            {"query": {"pages": [{"title": "Sky", "pageid": 9, "extract": "Blue"}]}},
            {"results": [{"id": "https://openalex.org/W123", "title": "Colors",
                          "abstract_inverted_index": {"red": [0, 2], "blue": [1]}},
                         {"id": "https://other.invalid/", "title": "Discard"}]},
            {"message": {"items": [{"title": ["Sea"], "DOI": "10.1/sea",
                                    "abstract": "<jats:p>Blue &amp; green</jats:p>"}]}},
        ]
        with patch("sources.fetch", side_effect=responses):
            docs, _ = study.collect("colors", sources.PROVIDERS)
        self.assertEqual([doc.body for doc in docs], ["Blue", "red blue red", "Blue & green"])
        self.assertEqual(docs[2].url, "https://doi.org/10.1/sea")

    def test_unrelated_query_abstains(self):
        self.assertEqual(relevance.rank("unrelated", fixtures(), relevance.INITIAL, 4), [])
