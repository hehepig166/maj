from io import BytesIO
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from wsgiref.util import setup_testing_defaults

from public_table import application


class PublicTableTest(unittest.TestCase):
    def test_distinct_tables_resume_and_archive(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            origin = 'http://example.test'
            app = application(root, origin)

            def request(name, cookie='', data=None, source=origin):
                env = {}
                setup_testing_defaults(env)
                payload = json.dumps(data).encode()
                env.update(PATH_INFO='/mahjong/'+name, REQUEST_METHOD='POST' if data else 'GET',
                           HTTP_COOKIE=cookie, HTTP_ORIGIN=source, CONTENT_TYPE='application/json',
                           CONTENT_LENGTH=str(len(payload)))
                env['wsgi.input'] = BytesIO(payload)
                meta = []
                body, = app(env, lambda status, headers: meta.extend((status, dict(headers))))
                return int(meta[0][:3]), meta[1], body

            code, headers, payload = request('state')
            self.assertEqual(code, 200)
            cookie = headers['Set-Cookie'].split(';')[0]
            state = json.loads(payload)
            first = state['id']
            self.assertEqual(state['policy'], 'situational-riichi')
            self.assertIn('arena-scale-64', state['models'])
            _, other, payload = request('state')
            self.assertNotEqual(first, json.loads(payload)['id'])
            self.assertNotEqual(cookie, other['Set-Cookie'].split(';')[0])
            app = application(root, origin)
            self.assertEqual(json.loads(request('state', cookie)[2])['id'], first)
            bad = request('move', cookie, dict(id=first, revision=0, action=0), 'http://other.test')
            self.assertEqual(bad[0], 403)
            switched = request('model', cookie, dict(id=first, revision=0, policy='arena-scale-64'))
            self.assertEqual(switched[0], 200)
            state = json.loads(switched[2])
            # Active games keep their chosen policy on restart.
            app = application(root, origin)
            self.assertEqual(json.loads(request('state', cookie)[2])['policy'], 'arena-scale-64')
            code, _, payload = request('move', cookie, dict(id=first, revision=state['revision'], action=0))
            self.assertEqual(code, 200)
            reset = dict(id=first, revision=json.loads(payload)['revision'])
            self.assertEqual(request('new', cookie, reset)[0], 400)
            save, = root.glob(f'*/matches/{first}.json')
            saved = save.read_bytes()
            self.assertTrue(json.loads(saved)['picks'])
            reset['abandon'] = True
            code, _, payload = request('new', cookie, reset)
            self.assertEqual(code, 200)
            state = json.loads(payload)
            self.assertNotEqual(state['id'], first)
            self.assertEqual((state['revision'], state['policy']), (0, 'situational-riichi'))
            self.assertEqual(request('new', cookie, reset)[0], 409)
            self.assertEqual(save.read_bytes(), saved)
            self.assertFalse(list(root.glob(f'*/finished/{first}.json.gz')))
            first = state['id']
            for _ in range(2000):
                if state['done'] and not state.get('winners'):
                    break
                data = dict(id=first, revision=state['revision'])
                if state.get('winners'):
                    route = 'next'
                else:
                    route = 'move'
                    data['action'] = 0
                code, _, payload = request(route, cookie, data)
                self.assertEqual(code, 200, payload[:200])
                state = json.loads(payload)
            else:
                self.fail('match failed to finish')
            self.assertEqual(request('replay', cookie)[0], 200)
            archive, = root.glob(f'*/finished/{first}.json.gz')
            with gzip.open(archive, 'rt') as stream:
                self.assertEqual(json.load(stream)['result']['ranks'], state['ranks'])
            code, _, payload = request('new', cookie, dict(id=first, revision=state['revision']))
            self.assertEqual(code, 200)
            self.assertNotEqual(json.loads(payload)['id'], first)
            self.assertEqual(json.loads(payload)['policy'], 'situational-riichi')
            self.assertTrue(archive.exists())
