import unittest

from paired import compare


class PairedTests(unittest.TestCase):
    def test_suggestion_order_is_not_a_commit_change(self):
        key = ('fr', 'un', 'cafe', 'café', 1)
        totals, _ = compare({key: ('café', 'a', 'b')}, {key: ('café', 'b', 'a')}, 'commit')
        self.assertEqual(totals, {'changed_commit': 0, 'different_lists': 1, 'order_only': 1})

    def test_equal_totals_can_hide_a_regression(self):
        first = ('fr', 'a', 'b', 'b', 1)
        second = ('fr', 'c', 'd', 'd', 1)
        left = {first: ('b',), second: ('x',)}
        right = {second: ('d',), first: ('y',)}
        _, changes = compare(left, right, 'next')
        self.assertEqual(changes, {'lost': {'b': 1}, 'gained': {'d': 1}})
        with self.assertRaisesRegex(ValueError, 'unpaired'):
            compare(left, {second: ('d',)}, 'next')
