"""Clock offset ms-s00 - ms-x00 through one open ssh session over the direct link: x00 writes a line, s00 answers
with its time_ns, x00 takes the midpoint. Keeps the 10 samples with the smallest round trip."""
import subprocess
import time

p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "charts-ops@192.168.100.2", "python3", "-u", "-c",
                      "'import sys,time\nfor l in sys.stdin: print(time.time_ns(), flush=True)'"],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
s = []
for i in range(60):
    a = time.time_ns(); p.stdin.write("x\n"); p.stdin.flush(); b = int(p.stdout.readline()); c = time.time_ns()
    if i >= 10:
        s.append((c - a, b - (a + c) / 2))
    time.sleep(0.05)
p.stdin.close(); p.wait()
s.sort()
best = s[:10]
off = sorted(o for _, o in best)
print(f"offset s00-x00 = {off[len(off) // 2] / 1e6:+.3f} ms (mediana de las 10 de menor rtt; rango "
      f"{off[0] / 1e6:+.3f} a {off[-1] / 1e6:+.3f} ms), rtt mín {best[0][0] / 1e6:.3f} ms, máx usado {best[-1][0] / 1e6:.3f} ms")
