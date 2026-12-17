# Prueba de conexión x00 → s00: inyección de FRBs simulados hacia pirate

Envía desde ms-x00 a ms-s00 minichunks de pirate con FRBs simulados, ruido y RFI de sitio, a la misma tasa que el
beamformer en vivo. En s00 corre la búsqueda (pirate + grouper + FETCH), y los resultados se cruzan con la verdad
(`injections.csv`). El beamformer y la GPU no intervienen: los minichunks se arman en Python con las mismas reglas
de int4 que `cudaChartsInt4Quantizer` (`test_charts/sim/int4_quantizer.py`).

## Cómo se mandan los datos

```
producer.py / producer_gpu.py (uno por shard)
   -> /dev/shm/frbinj/s{0,1}/mc_NNNNNNN.bin      un archivo por minichunk (registro rawFileRead)
   -> Kotekan: rawFileRead (pacing absoluto) -> buffer pirate_{0,1} (4 frames)
   -> pirateNetworkSend (protocolo de red de pirate, v2), una conexión TCP por shard
   -> ms-s00 192.168.100.2:5000 (enlace directo de 100 GbE, local_ip 192.168.100.1)
```

- **Formato:** un frame = un minichunk de un shard, 256 haces × 10752 canales finos × 256 muestras (1,0667 ms).
  Part A = float16 (scale, offset), Part B = int4 (−8 = enmascarado): 132·256·10752 = 363 MB por shard.
  Cada archivo es un registro de `rawFileRead`: uint32 con el tamaño de la metadata, la chartsMetadata
  (`fpga_seq_num` = 81920·m) y el frame.
- **Shards:** shard 0 manda `freq_channel_range` [0, 10752] y shard 1 [10752, 21504], los dos al mismo puerto;
  pirate junta los dos emisores. La metadata (`xengine_metadata`) es igual en los dos salvo `freq_channels`.
- **Ritmo:** un minichunk por shard cada 273,04 ms (chunk de 2048 muestras = 2,1843 s). Son ~2,66 GB/s,
  **~21,3 Gb/s** en el enlace con los dos shards.
- **Pacing absoluto:** `rawFileRead` publica el frame k en `frame_start_unix_ns + k·frame_period_ns` del reloj
  del sistema (cambio en `lib/stages/rawFileRead.*`, ver abajo). Así el minichunk de seq sale cuando su última muestra
  existiría en vivo: `unix_ns_at_seq_0 + (seq + 81920)·3333 ns`. Con `frame_period_us` (sleep después de cada frame)
  el atraso se acumulaba.
- **Tiempo:** `dt_ns_per_seq: 3333`, `seq_per_frb_time_sample: 320`; `unix_ns_at_seq_0` sale del bloque
  `gps_time.frame0_nano` que arma `run_injection.py`. El primer minichunk está alineado a 655360 seq.
- **Descartes:** `pirateNetworkSend` con `drop_frames: true` descarta un minichunk si el envío no da abasto
  ("Dropping frame", "sending is too slow"). Lo normal son unos pocos al conectar.

Ejemplo real (corrida 8, 2026-12-16): `ejemplo/kotekan.yaml`, `ejemplo/run_info.yaml` y
`ejemplo/send_timing_summary.txt` (período medio entre chunks 2,186 s, 30 descartes, todos al arrancar).

## Productores

- `producer.py` (CPU, variantes `norfi` y `rfi`): ruido + bloques de FRB precalculados (`prepare.py`) y, en `rfi`,
  8 series de RFI de sitio. Lee de `/mnt/A01/frb_test/injector256/prep_*` (~220 GB, no están en git) con un hilo de
  prefetch para no depender del disco.
- `producer_gpu.py` + `gpu_quant.py` (GPU con cupy, variante `rfiall`): RFI de sitio común a los 256 haces,
  cuantizador idéntico bit a bit al de Python. `validar_rfiall.py` revisa la estadística.
- El productor va ~30 minichunks adelante; si se atrasa, `rawFileRead` no encuentra el archivo siguiente, cierra su
  hilo y la corrida se pierde (Kotekan sigue conectado sin mandar nada).

## Scripts

| Script | Qué hace |
|---|---|
| `run_injection.py` | una corrida: arma la config de Kotekan, calienta la caché, lanza productores y Kotekan, guarda `injections.csv` y tiempos |
| `noche_*_ms_x00.py`, `rfiall_x00.py` | series de corridas coordinadas con s00: esperan a que pirate escuche, envían y copian la verdad a s00 |
| `prepare.py`, `select_*.py`, `schedule.py`, `prep_batches.sh` | preparan los FRBs (desde `.fil` de s00) y el calendario de inyección |
| `sink.py` | receptor local de prueba (loopback): revisa byte a byte los FRBs recibidos |
| `send_timing.py`, `clock_*.{py,sh}` | tiempos de envío y diferencia de reloj con s00 |
| `match.py`, `cruzar_*.sh` | cruce de candidatos con la verdad |
| `common.py` | constantes, metadata de pirate y rutas (`REPO` = este clon) |

Uso: ver `PROCEDIMIENTO.md`. Python: `~/venv-frb` (numpy, pyyaml, cupy-cuda12x para `rfiall`).

## Cambio en Kotekan

`rawFileRead` gana `frame_start_unix_ns` y `frame_period_ns` (pacing absoluto). Con los dos en 0 se comporta igual
que antes. Es código genérico: está en esta rama para que la prueba se pueda reproducir; hay que revisarlo antes de
llevarlo a `kotekan_charts_next`.
