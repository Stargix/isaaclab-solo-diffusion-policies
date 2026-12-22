import unittest

from scripts.research_comparison.audit_saved_sections import summarize


def row(index, sections):
    return {'actor': 'a', 'condition': ['route', index, .35, 'repeat_walk'],
            'sections': sections, 'all_sections': all(s['complete'] and s['conforms'] for s in sections),
            'arrived': True, 'tracking_pass': True, 'relative_arrival_time_error': 0.01}


class SavedSectionAuditTest(unittest.TestCase):
    def test_separates_coverage_and_observed_errors(self):
        ok = {'complete': True, 'conforms': True}
        bad = {'complete': True, 'conforms': False}
        missing = {'complete': False, 'conforms': False}
        result = summarize([row(0, [ok]), row(1, [missing]), row(2, [bad]),
                            row(3, [missing, bad])])['a:repeated']
        for category in ('neither', 'coverage_only', 'violation_only', 'both'):
            self.assertEqual(result[category], 1)

    def test_duplicate_rejected(self):
        example = row(0, [{'complete': True, 'conforms': True}])
        with self.assertRaises(ValueError):
            summarize([example, example])


if __name__ == '__main__':
    unittest.main()
