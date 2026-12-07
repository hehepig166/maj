"""Serve the browser regression with the same renderer used by both game modes."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from maj.replay import viewer_bundle


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path != '/viewer.js':
            return super().do_GET()
        bundle = viewer_bundle()
        self.send_response(200)
        self.send_header('Content-Type', 'text/javascript')
        self.send_header('Content-Encoding', 'gzip')
        self.send_header('Content-Length', str(len(bundle)))
        self.end_headers()
        self.wfile.write(bundle)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        print(f'http://127.0.0.1:{server.server_port}/tests/browser/table.html', flush=True)
        server.serve_forever()
