import json
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

from maj.agents import DrawDiscard, Shanten
from maj.environment import play
from maj.replay import record, write_html


class EmbeddedMatch(HTMLParser):
    def __init__(self):
        super().__init__()
        self.inside = False
        self.payload = ''

    def handle_starttag(self, tag, attrs):
        if tag == 'script':
            self.inside = dict(attrs).get('id') == 'match'

    def handle_endtag(self, tag):
        if tag == 'script':
            self.inside = False

    def handle_data(self, data):
        if self.inside:
            self.payload += data


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay = record(42, [Shanten(), DrawDiscard(), Shanten(), DrawDiscard()])

    def test_matches_normal_play(self):
        expected = play(42, [Shanten(), DrawDiscard(), Shanten(), DrawDiscard()])
        self.assertEqual(self.replay['result'], expected)
        self.assertEqual(self.replay['log'][0]['type'], 'start_game')
        self.assertEqual(self.replay['log'][-1]['type'], 'end_game')

    def test_choices_align_with_table_before_action(self):
        events = self.replay['log'][1:-1]  # same cursor convention as the playback UI
        choices = self.replay['choices']
        self.assertEqual(sum(map(len, choices.values())), self.replay['result']['decisions'])
        self.assertTrue(any(len(group) > 1 for group in choices.values()))
        for step, group in choices.items():
            for d in group:
                chosen = d['options'][d['chosen']]
                if chosen.startswith('discard '):
                    event = events[step]
                    self.assertEqual(event['type'], 'dahai')
                    self.assertEqual(event['actor'], d['seat'])
                    self.assertEqual(event['pai'], chosen.split()[1])

    def test_standalone_export(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'nested' / 'replay.html'
            write_html(self.replay, path)
            parser = EmbeddedMatch()
            parser.feed(path.read_text(encoding='utf-8'))
            saved = json.loads(parser.payload)
            self.assertEqual(saved['log'], self.replay['log'])
            self.assertEqual(saved['result']['scores'], self.replay['result']['scores'])
            self.assertEqual(saved['result']['seed'], '42')
