"""Crawl the pages of one site under a path prefix (2026-12-12, nsk sites of the user).
Breadth-first from START, same host, URL path must start with PREFIX, robots.txt respected (its crawl-delay too).
Saves each page as OUT/<n>.html and OUT/index.tsv (n, url).
Usage: python crawl_prefix.py START PREFIX OUT [--max 500] [--delay 1.0]
"""
import os, re, sys, time, urllib.parse, urllib.request, urllib.robotparser
START, PREFIX, OUT = sys.argv[1:4]
MAX = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 500
DELAY = float(sys.argv[sys.argv.index("--delay") + 1]) if "--delay" in sys.argv else 1.0
UA = "Mozilla/5.0 (compatible; lid-research-crawler/1.0)"
host = urllib.parse.urlparse(START).netloc
rp = urllib.robotparser.RobotFileParser(f"https://{host}/robots.txt"); rp.read()
DELAY = max(DELAY, float(rp.crawl_delay(UA) or rp.crawl_delay("*") or 0))
os.makedirs(OUT, exist_ok=True)
SKIP = re.compile(r"\.(pdf|jpe?g|png|gif|svg|webp|mp[34]|zip|docx?|xlsx?|pptx?|css|js|ico)$|/feed/?$|wp-json|/comments/", re.I)
seen, queue, n = {START}, [START], 0
idx = open(os.path.join(OUT, "index.tsv"), "a")
while queue and n < MAX:
    u = queue.pop(0)
    if not rp.can_fetch(UA, u): continue
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": UA}), timeout=60) as r:
            if "html" not in r.headers.get("Content-Type", ""): continue
            html = r.read().decode("utf-8", "replace")
    except Exception as e:
        print("fail", u, e, flush=True); time.sleep(DELAY); continue
    open(os.path.join(OUT, f"{n}.html"), "w").write(html); idx.write(f"{n}\t{u}\n"); idx.flush(); n += 1
    print(n, u, flush=True)
    for h in re.findall(r'href="([^"]+)"', html):
        v = urllib.parse.urljoin(u, h.replace("&amp;", "&")).split("#")[0].rstrip("/")
        p = urllib.parse.urlparse(v)
        if p.netloc == host and p.path.startswith(PREFIX) and not SKIP.search(p.path) and v not in seen:
            seen.add(v); queue.append(v)
    time.sleep(DELAY)
print("DONE", n, flush=True)
