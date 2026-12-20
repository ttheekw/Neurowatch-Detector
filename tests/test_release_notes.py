"""What the release notes of NeuroWatch Detect say it does."""

import re
import unittest

from test_release_workflow import UPLOAD, job, step


class ReleaseNotesTest(unittest.TestCase):
    def test_the_release_notes_promise_events_and_boxes_not_counts(self):
        # Detect reports each object as an event and draws its box; it counts nothing.
        notes = re.search(r'--notes "([^"]*)"', step(job("publish"), UPLOAD))
        self.assertIsNotNone(notes)
        self.assertNotRegex(notes.group(1).lower(), r"\bcount")
        self.assertIn("event", notes.group(1))
        self.assertIn("box", notes.group(1))


if __name__ == "__main__":
    unittest.main()
