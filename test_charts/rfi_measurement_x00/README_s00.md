# RFI real del sitio desde ms-x00

El modelo de RFI actual (`pirate/charts/05_site_rfi`) sale de una sola captura de 4,1 s y usa una FFT simple; kotekan usa un PFB de 4 tramos.

## Pendiente (el usuario lo dejó para mañana, anotado el 2026-12-12 03:15): recibir datos en vivo
El usuario preparó un kotekan que envía los datos upcanalizados de UNA antena. Ese día no envía nada; el receptor quedó detenido.

1. Confirmar que ms-x00 no está ocupado (el 12 observaba Vela, config de jpcontreras) y qué envía el kotekan del usuario: etapa, puerto, antena, 4 bits.
2. Receptor en ms-s00, separado de la sesión:
```
cd /mnt/Search/SX_256Beams; O=datasets/rfi_x00/vivo_<fecha>; mkdir -p $O
setsid nohup nice -n 5 /mnt/Search/software_and_tools/environments/s-engine/bin/python tools/rfi_x00/recibir_rfi.py $O \
  --ip 192.168.100.2 --port 5000 --horas 24 --espera 14400 > $O/receptor.log 2>&1 < /dev/null &
```
3. Prueba de 5 min: minichunks perdidos, varianza por canal (~4), eventos. Después, el día completo (hasta ~40 GB).

Espera el protocolo de pirate (`pirateNetworkSend`, `freq_channel_range` [0,10752] y [10752,21504], 320 espectros por muestra). No entiende `sengineNetworkSend`. No usar el puerto 5000 a la vez que pirate.

## Archivos
- `recibir_rfi.py`: receptor y análisis continuo (detalle en su encabezado). Probado con `prueba_receptor.py` (emisor falso, 1 antena). Una línea constante no se ve: kotekan resta el nivel de cada canal.
- `rfi_live.py`: alternativa para armar en ms-x00 la config antenas -> upcanalizador -> pirate, con un beam por antena. Revisado su YAML; nunca corrido en kotekan.
- `diagnostico_x00.py`: solo lee; qué kotekan corre en ms-x00.
- `por_voltajes/`: versión anterior, por capturas de voltajes. Reemplazada.
