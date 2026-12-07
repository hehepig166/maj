import json
import socket
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlsplit
from maj.replay import viewer_bundle


class PlayServerTests(unittest.TestCase):
    def test_idle_connection_and_simultaneous_moves(self):
        with tempfile.TemporaryDirectory() as directory:
            save = Path(directory) / 'table.json'
            with subprocess.Popen(
                [sys.executable, '-m', 'scripts.play', '--port', '0', '--save', str(save)],
                stdout=subprocess.PIPE, text=True,
            ) as server:
                try:
                    url = urlsplit(server.stdout.readline().strip())
                    self.assertIsNotNone(url.port)

                    def request(path, data=None):
                        conn = HTTPConnection(url.hostname, url.port, timeout=5)
                        try:
                            if data is None:
                                conn.request('GET', path)
                            else:
                                conn.request('POST', path, json.dumps(data),
                                             {'Content-Type': 'application/json'})
                            response = conn.getresponse()
                            return response.status, response.read()
                        finally:
                            conn.close()

                    # Browsers may preconnect and then leave the socket idle.
                    with socket.create_connection((url.hostname, url.port), timeout=5):
                        self.assertEqual(request('/')[0], 200)
                        self.assertEqual(request('/viewer.js'), (200, viewer_bundle()))
                        status, body = request('/state')
                        self.assertEqual(status, 200)
                        state = json.loads(body)
                        self.assertEqual(request('/policy-choices?id=previous&event=1')[0], 409)
                        choices_url = '/policy-choices?id=' + state['id']
                        self.assertEqual(request(choices_url + '&event=invalid')[0], 400)
                        self.assertEqual(request(choices_url), (200, b'{}'))
                        move = dict(id=state['id'], revision=state['revision'], action=0)
                        with ThreadPoolExecutor(max_workers=2) as pool:
                            results = list(pool.map(lambda _: request('/move', move), range(2)))
                        self.assertEqual(sorted(status for status, _ in results), [200, 409])
                        self.assertEqual(json.loads(request('/state')[1])['revision'], 1)
                        self.assertEqual(json.loads(save.read_text())['picks'], [0])
                        self.assertIn('retreat-context', state['models'])
                        switch = dict(id=state['id'], revision=1, policy='retreat-context')
                        self.assertEqual(request('/model', dict(switch, policy='unknown'))[0], 400)
                        self.assertEqual(request('/model', dict(switch, revision=0))[0], 409)
                        status, body = request('/model', switch)
                        switched = json.loads(body)
                        self.assertEqual((status, switched['id'], switched['revision'], switched['policy']),
                                         (200, state['id'], 2, 'retreat-context'))
                        self.assertEqual(switched['ai_frames'], [])
                        self.assertEqual(json.loads(save.read_text())['picks'], [0])
                finally:
                    server.terminate()
