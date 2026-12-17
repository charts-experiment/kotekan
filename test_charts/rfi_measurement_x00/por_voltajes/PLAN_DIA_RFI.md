# Un día de RFI real en ms-x00: plan

> **Desactualizado desde 2026-12-12, 03:15.** Se tomarán los datos ya upcanalizados por la etapa de Juan Pablo (rama `feat/beamform64-network-send`, `charts/config/64antennas_beamform_live.yaml`), no voltajes. Falta adaptar el lector y rehacer tamaños y pasos.

**Objetivo:** pasar de un solo bloque de RFI de 4,1 s (2026-09-02) a un modelo representativo de un día, más los eventos relevantes a 3,33 us. Sirve para entrenar FETCH con unas capturas y probarlo con otras, y para saber cada cuánto actualizar la máscara de canales.

## Qué se guarda (24 h, una captura de 4,2 s cada 5 min, ~288)
| Qué | Por captura | En el día |
|---|---|---|
| Modelo compacto (líneas, ruido, RFI rápida, lo débil a 17 ms) | ~3 MB | ~0,8 GB |
| Voltajes a 3,33 us de los eventos más fuertes, UNA antena | 0,1-7 MB | 0,1-2 GB |
| Espectro completo de control, 1 de cada 24 | 170 MB | ~2 GB |
| **Total** | | **~3-5 GB** |

Se procesan 4 antenas en memoria y se guardan los voltajes de una (la primera de `--antenas`). El modelo es el promedio de las 4: pesa lo mismo que el de una, baja el ruido y evita confundir la falla de una antena con RFI. Los crudos (3,4 GB con 4 antenas, 18,6 GB con 22) se borran tras cada captura.

## Qué se pide
- ms-x00 por 24 h, sin otra observación, con los receptores encendidos, y 30-60 min antes para probar con quien administra kotekan.
- Copia de `corr_vela.yaml` cambiando `num_saved_antennas: 4`, `selected_antennas` (en `baseband_capture` y `baseband_save`) y `output_dir`.
- Permiso para borrar los crudos: kotekan corre con sudo y los archivos quedan de root. Sin eso el disco se llena (~1 TB en el día). Correr el script con sudo o dar permiso a la carpeta.
- Al menos 12 GB de RAM libres (medido: 10,4 GB) y numpy.

## El día
1. Arrancar kotekan con la config nueva.
2. `python3 capturar_rfi.py --raw <output_dir> --out /mnt/A01/rfi_biblioteca --estado`
3. Una captura: `python3 capturar_rfi.py --raw <output_dir> --out /mnt/A01/rfi_biblioteca --antenas <4> --horas 0 --control 1`. Revisar señal, saturación, tiempo (< 5 min) y que los crudos se borraron.
4. El día:
```
setsid nohup nice -n 19 ionice -c3 python3 capturar_rfi.py --raw <output_dir> --out /mnt/A01/rfi_biblioteca \
  --antenas <4> --horas 24 --max-gb 50 --libre-gb 1000 > rfi.log 2>&1 < /dev/null &
```
5. Revisar `rfi.log` a la hora. Se detiene tras 5 fallas seguidas.

## Después
Copiar `/mnt/A01/rfi_biblioteca` a ms-s00 y correr `modelo_dia.py BIBLIOTECA SALIDA`: agrupa el día en estados representativos, con cuánto tiempo ocupa cada uno, y los escribe en el formato de `SiteRfi`.

## Probado y por probar
- Probado en ms-s00 con un kotekan falso: líneas nuevas, RFI rápida en un canal, impulso de 33 us, borrado, modelo del día y lectura con `SiteRfi`. El modelo reproduce el espectro completo con correlación 0,97-0,996 en celdas de 17 ms x 0,3 MHz.
- A tamaño real (4 antenas, 4,2 s, 1,1 % de píxeles rápidos simulados): 154 s y 10,4 GB de RAM, con ms-s00 ocupado.
- Por probar: kotekan y datos reales. No usar `--larga-cada`: 20 s necesitarían demasiada memoria.
