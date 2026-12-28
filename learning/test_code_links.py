"""Read-only regressions for the optional local counterpart navigation."""
import json
from pathlib import Path
import unittest
import link_code


class CodeLinksTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(link_code.SNAPSHOT.read_text(encoding='utf-8'))

    def test_all_reviewed_pages_use_a_shared_loader(self):
        self.assertEqual(len(self.data['sources']), 177)  # 173 articles + four historical aliases
        for source in self.data['sources']:
            text = (link_code.SITE / source).read_text(encoding='utf-8')
            # Aliases redirect to the merged parent; they do not need another loader.
            if 'http-equiv="refresh"' not in text:
                self.assertTrue('lesson.js' in text or 'study.js' in text, source)

    def test_reading_has_no_false_run_link(self):
        for source in ['foundations/product-decisions/foundation-prompt.html',
                       'practice/design-debug/deep-dives/technical-decisions-collaboration.html']:
            self.assertNotIn(source, self.data['sources'])

    def test_every_question_has_one_precise_anchor(self):
        questions = json.loads((link_code.SITE / '_source/interview.json').read_text(encoding='utf-8'))
        self.assertEqual(self.data['questions'], [r['id'] for r in questions])
        self.assertEqual(len(set(self.data['questions'])), 25)

    def test_generated_outputs_are_fresh_and_confined(self):
        for path, content in link_code.artifacts(self.data).items():
            self.assertTrue(path.resolve().is_relative_to(link_code.HERE))
            self.assertEqual(path.read_text(encoding='utf-8'), content, str(path))
        script = (link_code.SITE / '_assets/code-links.js').read_text(encoding='utf-8')
        self.assertNotIn('fetch(', script)
        self.assertNotIn('innerHTML', script)
        self.assertIn('textContent', script)


if __name__ == '__main__':
    unittest.main(verbosity=2)
