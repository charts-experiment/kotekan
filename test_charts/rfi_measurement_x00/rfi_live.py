#!/usr/bin/env python3
"""Antenas reales -> upcanalizador de Juan Pablo -> 4 bits -> ms-s00 (recibir_rfi.py). Se corre en ms-x00.

Se arma a partir de charts/scripts/sengine_live.py (que no se modifica): cambia la salida s-engine por la de pirate
(cudaChartsMinichunkOutput + pirateNetworkSend) y usa pesos 'un beam = una antena'. Solo escribe archivos; no corre kotekan.
  python3 rfi_live.py probe --out DIR                       luego: sudo build/kotekan/kotekan -c DIR/probe.yaml   (~5 s)
  python3 rfi_live.py live  --out DIR --antenas 0 4 32 37   luego: sudo build/kotekan/kotekan -c DIR/live.yaml    (Ctrl-C para parar)
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np

def pesos(bw, out, shard, antenas, nb):
    """[beam, canal fino, elemento] complex64: 1 en la antena del beam, 0 en el resto. Beams sobrantes en 0 (salen enmascarados)."""
    f = bw.shard_frequencies_hz("fine", shard); p = out / f"pesos_shard{shard}.npy"; raw = bw.charts_logical_to_kotekan_raw_indices()
    col = [int(np.flatnonzero(np.asarray(raw) == a)[0]) for a in antenas]                    # raw = 63 - a: es su propia inversa
    assert col == [63 - a for a in antenas], "cambió el orden de elementos de kotekan: revisar"
    W = np.lib.format.open_memmap(p, "w+", np.dtype("<c8"), (nb, len(f), 64)); W[:] = 0
    for b, c in enumerate(col): W[b, :, c] = 1
    W.flush(); del W; h = hashlib.sha256()
    with open(p, "rb") as fo:
        while x := fo.read(1 << 24): h.update(x)
    d = dict(format="charts_beamformer_weights", version=3, mode="fine", shard=shard, dtype="complex64", element_order="kotekan_raw", normalization="none", shape=[nb, len(f), 64], upchannelization_factor=32,
             frequency_hz=dict(first=float(f[0]), last=float(f[-1]), nu0_hz=300e6, dnu_hz=300e3), sha256=h.hexdigest(), gain=dict(calibrated=False),
             inputs=dict(calibration_note="un beam = una antena (charts_logical): " + " ".join(map(str, antenas))))
    p.with_suffix(".json").write_text(json.dumps(d, indent=1)); return str(p), str(p.with_suffix(".json"))

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("cmd", choices=("probe", "live")); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path.home() / "kotekan_beamform_send"); p.add_argument("--antenas", type=int, nargs="+", default=[0, 4, 32, 37])
    p.add_argument("--server-ip", default="192.168.100.2"); p.add_argument("--local-ip", default="192.168.100.1"); p.add_argument("--port", type=int, default=5600); p.add_argument("--frames", type=int, default=100); a = p.parse_args()
    sys.path[:0] = [str(a.repo / "charts/scripts"), str(a.repo)]
    import sengine_live as sl, build_beamformer_weights as bw
    nb, n, out = 128, len(a.antenas), a.out.resolve(); a.num_beams = nb; out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "probe": sl.probe(a); print("(después de correrlo: rfi_live.py live, no sengine_live.py)"); return
    filas = sl.read_probe(out); f0 = [t * 1000 - round(s * sl.SPECTRUM_NS) for s, t in filas]; cfg = sl.base_config(nb, out); cfg["gps_time"] = {"frame0_nano": min(f0)}
    cfg["run_metadata"]["signal_antennas"] = a.antenas
    meta = dict(zone_nfreq=[21504], zone_freq_edges=[299.85, 501.45], beamset=1, beam_ids=list(range(n)), beam_positions_x=[round(.01 * i, 4) for i in range(n)], beam_positions_y=[0.] * n, dt_ns_per_seq=3333, seq_per_frb_time_sample=320,
                noise_variance=1., tel_origin_itrs_lat_deg=-33.42125, tel_origin_itrs_lon_deg=-70.8637, tel_grid_x_axis=[1., 0., 0.], tel_grid_y_axis=[0., 1., 0.], tel_dish_elev_axis=[1., 0., 0.], tel_dish_vert_axis=[0., 0., 1.],
                tel_dish_coelev_deg=0., tel_dish_separation_x_m=.6, tel_dish_separation_y_m=.6, unix_ns_at_seq_0=min(f0))
    for s in (0, 1):
        g = cfg[f"gpu_beamformer_{s}"]; cfg.pop(f"sengine_buf_{s}"); cfg[f"write_exposure_{s}"] = {"kotekan_stage": "dropAllFrames", "in_buf": f"exposure_buf_{s}"}
        cfg[f"pirate_buf_{s}"] = dict(cfg[f"exposure_buf_{s}"], num_frames=8, frame_size=n * 10752 * 132); g["out_buffers"] = {"pirate": f"pirate_buf_{s}", "exposure": f"exposure_buf_{s}"}; cmds = []; w, d = pesos(bw, out, s, a.antenas, nb)
        for c in g["commands"]:
            if c["name"] == "cudaOutputData" and c["out_buf"] == "sengine": continue
            if c["name"] == "cudaChartsBeamformerCommand":
                for k in ("gpu_mem_sengine", "out_buf_sengine"): c.pop(k)
                c.update(pirate_ring_minichunks=4, gpu_mem_pirate_ring=f"charts.pirate_ring.shard{s}", int4_center="clipped_mean", weights_file=w, weights_descriptor=d)
                cmds.append({"name": "cudaChartsMinichunkOutput", "in_buf": "raw", "out_buf": "pirate", "gpu_mem_pirate_ring": f"charts.pirate_ring.shard{s}", "copy_beam_range": [0, n], "cuda_stream": 1})
            cmds.append(c)
        g["commands"] = cmds
        cfg[f"pirate_send_{s}"] = dict(kotekan_stage="pirateNetworkSend", log_level="info", in_buf=f"pirate_buf_{s}", server_ip=a.server_ip, server_port=a.port, local_ip=a.local_ip, num_beams=n, freq_channel_range=[10752 * s, 10752 * (s + 1)], ack=False, xengine_metadata=meta)
    cfg.pop("sengine_frame_bytes"); sl.write(cfg, out / "live.yaml")
    print(f"escrito {out}/live.yaml: antenas {a.antenas}, {n * 21504 * 937.5 / 2 / 1e6:.0f} MB/s hacia {a.server_ip}:{a.port}\nPrimero, en ms-s00: recibir_rfi.py. Luego: sudo {a.repo}/build/kotekan/kotekan -c {out}/live.yaml")
if __name__ == "__main__": main()
