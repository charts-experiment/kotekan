# Medición de RFI del sitio con las antenas reales (x00 → s00)

Objetivo: medir RFI real durante un día y guardar solo lo representativo, en vez de los datos completos. Hoy el modelo
de RFI de sitio (`pirate/charts/05_site_rfi`) sale de una sola captura de 4,1 s (2026-09-02), y FETCH se entrena y se
prueba con ese mismo RFI. Hace falta RFI independiente para validar FETCH y para saber cada cuánto actualizar la
máscara de canales.

**Estado:** el código está escrito y el receptor se probó con un emisor falso. Nunca se corrió con datos en vivo:
`rfi_live.py` genera la config de Kotekan, pero esa config no se ha corrido.

## Cadena

```
RFSoC (DPDK) -> Kotekan en ms-x00: upcanalizador (PFB fijo, U = 32) -> "beamformer" con pesos 1 beam = 1 antena
   -> cuantizador int4 -> cudaChartsMinichunkOutput -> pirateNetworkSend
   -> ms-s00: recibir_rfi.py (habla el protocolo de pirate; no necesita pirate)
```

- Los datos son los upcanalizados que produce `cudaChartsBeamformerCommand` (21 504 canales de 9,375 kHz, 1,0667 ms,
  4 bits), no voltajes. Cada beam lleva una sola antena: los pesos valen 1 en esa antena y 0 en las demás (antenas por
  defecto: 0, 4, 32 y 37, en orden charts_logical).
- El formato y el envío son los mismos que en la prueba de inyección (`test_charts/frb_injection_x00_to_s00/README.md`,
  rama `connection_test_x00_to_s00_GB`): dos shards, `freq_channel_range` [0, 10752] y [10752, 21504].

## Qué se guarda (reducción de datos)

`recibir_rfi.py` analiza todo el tiempo en bloques de 4096 muestras (4,37 s) y guarda de la primera antena:

| Salida | Contenido |
|---|---|
| `estadistica/HHH.npz` | por bloque y canal de 0,3 MHz: media, varianza, fracción a fondo de escala y enmascarada; por canal fino, la suma de cada hora |
| `eventos/*.npz` | los eventos más fuertes de cada 10 min (`--max-eventos` por tipo): banda ancha (toda la banda, ~0,55 s) y angostos (7 canales de 0,3 MHz) |
| `eventos.csv` | todos los eventos, también los que no se guardan, con `antenas` = en cuántas de las otras antenas aparece |
| `continuo/HHH.i4` | los primeros `--continuo-s` segundos (120) de cada hora completos en 4 bits, para pasarlos por pirate y FETCH |

Un día completo pesa hasta ~40 GB. Ojo: el cuantizador resta el nivel y divide por el ruido de cada canal (~1 s), así
que una línea constante no se ve; sus cambios sí.

## Uso

En ms-x00 (necesita sudo para DPDK y el correlador detenido, porque usa los mismos puertos de red y la GPU):
```
python3 rfi_live.py probe --out DIR      # luego: sudo build/kotekan/kotekan -c DIR/probe.yaml   (~5 s, mide seq y time0)
python3 rfi_live.py live  --out DIR --antenas 0 4 32 37
sudo build/kotekan/kotekan -c DIR/live.yaml                       # Ctrl-C para parar
```
En ms-s00, antes de arrancar Kotekan (puerto 5600 por defecto en los dos scripts; no usar el de pirate mientras corre):
```
O=datasets/rfi_x00/vivo_<fecha>; mkdir -p $O
setsid nohup nice -n 5 python3 recibir_rfi.py $O --ip 192.168.100.2 --port 5600 --horas 24 --espera 14400 \
  > $O/receptor.log 2>&1 < /dev/null &
```
El puerto del receptor y el de `pirateNetworkSend` en `live.yaml` tienen que coincidir.

Primero una prueba de 5 min: minichunks perdidos, varianza por canal (~4) y eventos. Después, el día completo.

## Archivos

| Archivo | Qué hace |
|---|---|
| `rfi_live.py` | genera `probe.yaml` y `live.yaml` (desde `charts/scripts/sengine_live.py`, sin modificarlo) y los pesos 1 beam = 1 antena |
| `recibir_rfi.py` | receptor y análisis continuo en ms-s00 |
| `prueba_receptor.py` | emisor falso de 1 antena para probar el receptor |
| `diagnostico_x00.py` | solo lee: qué Kotekan corre en ms-x00 |
| `README_s00.md` | notas originales en ms-s00 |
| `por_voltajes/` | versión anterior, por capturas de voltajes (`PLAN_DIA_RFI.md`); reemplazada por la de datos upcanalizados |
