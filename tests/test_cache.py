"""Cache tests: finished sessions are kept forever, but a refresh fetches again."""
import io, json, time, tempfile, urllib.request
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
import os
import lap_analyser_upgraded as la
calls = []
class R:
    def __init__(self, data): self.b = io.BytesIO(json.dumps(data).encode())
    def read(self, *a): return self.b.read(*a)
    def __enter__(self): return self
    def __exit__(self, *a): pass
def fake_urlopen(req, timeout=0):
    calls.append(req.full_url); return R([{"n": len(calls)}])
urllib.request.urlopen = fake_urlopen
la.time.sleep = lambda s: None
with tempfile.TemporaryDirectory() as d:
    a = la._openf1_get("sessions", {"year": 2024}, cache_dir=d)
    b = la._openf1_get("sessions", {"year": 2024}, cache_dir=d)             # cached forever
    assert a == b == [{"n": 1}] and len(calls) == 1
    c = la._openf1_get("sessions", {"year": 2024}, cache_dir=d, max_age=3600)  # fresh enough
    assert c == [{"n": 1}] and len(calls) == 1
    f = [os.path.join(d, x) for x in os.listdir(d)][0]
    old = time.time() - 7200; os.utime(f, (old, old))
    e = la._openf1_get("sessions", {"year": 2024}, cache_dir=d, max_age=3600)  # stale -> fetched again
    assert e == [{"n": 2}] and len(calls) == 2
    g = la._openf1_get("sessions", {"year": 2024}, cache_dir=d, max_age=3600)  # and fresh again
    assert g == [{"n": 2}] and len(calls) == 2
    h = la._openf1_get("sessions", {"year": 2024}, cache_dir=d)               # no max_age: whatever is cached
    assert h == [{"n": 2}]
    n = len(calls)
    la.DEFAULT_MAX_AGE = 0                                                      # "refresh" mode
    k = la._openf1_get("sessions", {"year": 2024}, cache_dir=d)
    assert len(calls) == n + 1 and k == [{"n": n + 1}]
    la.DEFAULT_MAX_AGE = None
    k2 = la._openf1_get("sessions", {"year": 2024}, cache_dir=d)
    assert len(calls) == n + 1 and k2 == k                                     # back to keep-forever
print("max_age cache behaviour OK")
