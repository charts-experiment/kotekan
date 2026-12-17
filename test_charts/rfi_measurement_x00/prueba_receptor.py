"""Prueba de recibir_rfi.py con un emisor falso (mismo protocolo que pirateNetworkSend).  python prueba_receptor.py CARPETA [ANTENAS]"""
import json, socket, struct, subprocess, sys, time, csv
from pathlib import Path
import numpy as np
O = Path(sys.argv[1]); NB = int(sys.argv[2]) if len(sys.argv) > 2 else 1; NF, N = 10752, 48; g = np.random.default_rng(0); port = 5655
r = subprocess.Popen([sys.executable, Path(__file__).parent / "recibir_rfi.py", O, "--ip", "127.0.0.1", "--port", str(port), "--espera", "8", "--continuo-s", "5"]); time.sleep(2); C = []
for s in (0, 1):
    c = socket.create_connection(("127.0.0.1", port)); t = json.dumps(dict(freq_channels=list(range(s * NF, (s + 1) * NF)), beam_ids=list(range(NB)), unix_ns_at_seq_0=1797055000 * 10**9)).encode() + b"\0"; c.sendall(struct.pack("<III", 0xF4BF4B02, 0, len(t)) + t); C.append(c)
t0 = time.time()
for m in range(16, 16 + N):
    for s in (0, 1):
        x = g.normal(0, 2, (NB, NF, 256)).astype(np.float32)
        if m == 40: x[:, :, 100:104] += 1.                                                   # banda ancha, 4 muestras: muestra 10340
        if m == 50 and s == 1: x[:, 200 * 32:201 * 32, 64:80] += 4                           # angosta, canal 536: muestra 12864
        q = np.clip(np.rint(x), -7, 7).astype(np.int8); q[:, 5] = -8; q = q.view(np.uint8) & 15
        C[s].sendall(struct.pack("<IQ", 0xF4BF4B02, m * 81920) + np.zeros(NB * NF * 4, np.uint8).tobytes() + (q[..., ::2] | q[..., 1::2] << 4).tobytes())
[c.close() for c in C]; r.wait(); print(f"{N*256*320/3e5:.1f} s de datos"); print(open(O / "eventos.csv").read()); print("esperado: ancha ~10340 (4 muestras); angosta canal 536, muestra 12864")
for f in sorted((O / "eventos").glob("*")): z = np.load(f); print(f.name, z["i4"].shape, f.stat().st_size)
z = np.load(next((O / "estadistica").glob("*"))); print("varianza media", z["gruesos"][:, 300, 1].mean(), "(esperado ~4.0)")
