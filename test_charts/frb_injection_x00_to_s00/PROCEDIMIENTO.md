# Prueba de inyección FRB desde ms-x00

Responde siempre en español. Horas: el sistema de x00 está en PST (America/Los_Angeles); la hora de Chile es +5 h.
Da las horas al usuario en hora de Chile (`TZ=America/Santiago date`).

## Dónde está todo

- Inyector: `/mnt/A01/frb_test/injector256` (NO `~/frb_tests/injector`, que no existe; corrige las instrucciones de s00
  que lo usen). Venv: `~/venv-frb/bin/python`.
- `run_injection.py`: una corrida (productores → `/dev/shm/frbinj` → Kotekan rawFileRead → pirateNetworkSend → s00:5000).
  Variantes `norfi`, `rfi` (productor en CPU) y `rfiall` (productor en GPU, `producer_gpu.py`).
- Scripts de noche que manda s00 (`noche_*_ms_x00.py`): esperan a que pirate escuche en el 5000 con la carpeta de la
  corrida, envían, y copian `run_info.yaml`, `injections.csv` y tiempos a s00. Opciones `--check`, `--probe`, `--desde N`.
- Corridas de Kotekan: `~/frb_tests/runs/<fecha Chile>_inj_<variante>[_noise]/` (kotekan.log, send_timing_summary.txt).
- Resultados de la búsqueda en s00: `/mnt/Search/SX_256Beams/runs/<fecha>/<campaña>/<corrida>/` (receptor.log en la
  carpeta de la campaña). ssh: `ssh -o BatchMode=yes charts-ops@192.168.100.2` (solo lectura salvo que el usuario pida otra cosa).
- Campañas y notas: `~/frb_tests/campanas/`.

## 1. Antes de enviar: quién está usando la máquina

```
who; uptime; free -g | sed -n 2p
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; pgrep -a kotekan
ps -eo user,pid,stat,pcpu,pmem,rss,etime,cmd --sort=-rss | head -15 | cut -c1-180
ps -eo user,pid,stat,etime,cmd | awk '$3 ~ /D/' | head          # procesos esperando disco
iostat -dmx sda 2 2 | tail -1                                    # /mnt/A01 es /dev/sda: HDD USB, ~270 MB/s
du -sh /dev/shm/* 2>/dev/null | sort -h | tail -5; df -h /dev/shm | tail -1
```

Clasifica cada proceso que estorbe y **recomienda** qué hacer, con el comando listo:

| Estorba si… | Por qué |
|---|---|
| usa la GPU (Kotekan del correlador, otros) | la variante `rfiall` necesita ~13 GiB de GPU; las reglas de x00 piden no compartirla con el correlador |
| es otro `kotekan` | `--check` se niega; compite por CPU y red |
| ocupa >100 GB de RAM | expulsa de la caché los ~220 GB que lee el productor |
| lee/escribe mucho en `/mnt/A01` (estado `D`, `%util` alto) | el productor lee de ese disco |
| deja archivos grandes en `/dev/shm` | el envío necesita ~15 GiB libres |

Cómo distinguir lo que no se está usando: `%CPU` ~0 y sin E/S durante minutos, `etime` de horas o días, dueño sin sesión
en `who`, o restos nuestros de corridas anteriores (`run_injection`, `producer*.py`, `kotekan -b 127.0.0.1:1235x`,
`sink.py`, `cat prep_rfi/...`). Antes de recomendar cortar algo, mira su línea de comando y su carpeta de trabajo
(`ls -l /proc/<pid>/cwd`).

Comandos (siempre por PID, nunca `pkill -f`: el patrón aparece en la propia línea de comando del shell y lo mata):

- **Procesos nuestros (charts-ops):** puedes detenerlos tú: `kill -INT <pid>`; si a los 30 s sigue vivo, `kill -9 <pid>`.
  Después `rm -rf /dev/shm/frbinj`.
- **Procesos de otro usuario o de root:** no los detengas tú. Dale al usuario el comando para que lo corra con `!` en el
  prompt (pide su clave), y recomiéndale avisar al dueño:
  ```
  ! sudo kill -INT <pid>          # Kotekan: -INT es como Ctrl-C, cierra ordenado y suelta GPU y NIC
  ! sudo kill -9 <pid>            # solo si no terminó en ~30 s
  ```
  Para archivos de otro usuario en `/dev/shm`: muéstrale ruta, dueño y tamaño, y pídele al usuario que lo coordine;
  no los borres.
- Para saber de quién es un Kotekan lanzado con sudo: la ruta del config (`/data/corr/...` = correlador, de jpcontreras).

## 2. Revisar y lanzar

1. Si s00 manda un script nuevo: tráelo a una carpeta temporal, compáralo con el anterior (`diff`) y dile al usuario qué
   cambia (corridas, carpeta de campaña). Recién entonces cópialo a `/mnt/A01/frb_test/injector256`.
2. `~/venv-frb/bin/python <script> --check`: debe decir "revisión: todo bien". Si dice "PROBLEMA", explícalo y aplica la
   sección 1. Ojo: "hay otra inyección corriendo" puede ser falso si otro shell tuyo contiene `run_injection.py` en su
   línea de comando.
3. `--probe` (o el `--check`) dice qué corrida escucha pirate en s00. Si no coincide con la primera corrida del script
   (p. ej. s00 avanzó a la siguiente tras una falla), no lances: ofrece mandar desde esa corrida (`--desde N`) o que s00
   relance desde la que falta.
   El receptor de s00 aborta si pasan ~15 min sin datos ("metadata: different or not received") y vuelve a escuchar
   solo. Si pirate lleva >10 min escuchando (mira `receptor.log` en s00), no lances: espera el ciclo siguiente o pide
   a s00 que lo reinicie; si no, conectas justo cuando se cierra y la corrida se corta ("Connection reset by peer",
   luego "not connected").
4. Caché: `run_injection.py` ya lee a la caché todo lo que la corrida necesita antes de arrancar (línea "cache: … GiB in
   … s" en su salida) y espera 10 minichunks por productor antes de arrancar Kotekan. Con caché caliente toma ~1–2 min;
   fría, ~15 min (pirate espera ese tiempo). Si otro proceso ocupó mucha RAM, avísale al usuario que el arranque será lento.
5. Lanzar:
   ```
   cd /mnt/A01/frb_test/injector256
   setsid nohup ~/venv-frb/bin/python <script> [--desde N] > <log> 2>&1 < /dev/null &
   ```
   Queda corriendo aunque el usuario se desconecte.

## 3. Vigilar

- Monitor sobre el log con `grep -E "enviando|copia|no terminó|detenido|PROBLEMA|terminaron|Traceback|Error"`.
- A los ~90 s de cada "enviando", revisa la corrida nueva:
  ```
  R=$(ls -dt ~/frb_tests/runs/*_inj_* | head -1)
  grep -cE "FATAL|ERROR" $R/kotekan.log; grep -c "Dropping frame" $R/kotekan.log
  ls /dev/shm/frbinj/s0 | head -1; ls /dev/shm/frbinj/s0 | tail -1          # ~10 archivos de ventaja
  curl -s localhost:12351/buffers | python3 -m json.tool | grep last_frame_arrival_time
  ```
  `last_frame_arrival_time` debe avanzar. Normal: 3 tramos descartados al arrancar.
- **Kotekan detenido** (archivos en `/dev/shm` sin leer, `last_frame_arrival_time` quieto, sigue conectado): rawFileRead
  cerró su hilo porque faltó el siguiente archivo (productor atrasado: caché fría o disco ocupado). La corrida no se
  recupera: detén por PID el script de noche, `run_injection`, los productores y nuestro Kotekan; limpia `/dev/shm/frbinj`;
  renombra el log (`.fallida_<hora>`); arregla la causa; y pide a s00 mover la carpeta a `.descartada_<hora>` y relanzar
  el receptor desde esa corrida.
  Causa vista el 2026-12-16 (corrida 8 c96): parte de la caché expulsada a mitad de corrida + tramo con ~10 FRB a la
  vez; el productor bajó a 0,3–0,6 s por minichunk. Desde entonces `producer.py` precarga en un hilo los bloques de
  los próximos 200 minichunks y va 30 adelante (antes 10). Mira `producer.rfi.s*.log` (3.ª columna: s por minichunk;
  debe quedar < 0,27).
- Descartes "sending is too slow" después del arranque = el receptor de s00 no da abasto; no es x00. Indica en qué
  minichunks (`seq / 81920`) y sugiere revisarlo en s00.

## 4. Al terminar

- Por corrida: horas de inicio y fin (Chile), tramos descartados, errores, "copia ok", período de chunk
  (`send_timing_summary.txt`, nominal 2,1843 s).
- `/dev/shm/frbinj` limpio, ningún proceso nuestro vivo.
- Un mensaje corto listo para pegar a s00 si hubo algo que deban hacer o revisar.
