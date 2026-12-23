# Halden AX-210 Environmental Gateway: User Manual

The AX-210 collects readings from up to 32 wireless probes and forwards them to the Halden cloud. It is designed for offices, greenhouses and small storage rooms.

## Installation
Mount the gateway on an interior wall between 1.5 and 2 metres above the floor, away from radiators. Connect the supplied 12 V adapter. The status light turns amber while the unit starts and solid green after about 40 seconds. If the building has thick concrete walls, place the gateway within 25 metres of the farthest probe.

## Joining probes
Hold the PAIR button for five seconds until the light blinks blue, then pull the battery tab on the probe. Pairing mode closes by itself after three minutes. Each probe reports every ten minutes by default; the interval can be shortened to two minutes, which roughly halves battery life.

## Power loss
The AX-210 has no internal battery. When mains power fails, probes keep up to 48 hours of readings in their own memory and upload them once the gateway returns. Readings older than that are overwritten.

## Status codes
E-14 means the gateway cannot reach the time server; check that outbound UDP port 123 is open. E-22 means two probes share the same address, so remove one and pair it again. E-31 means the storage card is full or worn out and must be replaced with an industrial-grade card of at least 8 GB.

## Factory reset
Insert a paperclip into the hole next to the network socket and hold for 15 seconds until the light turns white. A reset erases the Wi-Fi settings and probe list but does not delete readings already stored in the cloud.

## Care
Wipe the case with a dry cloth. Do not use alcohol, which clouds the display window. The operating range is 0 to 45 degrees Celsius. The unit is not sealed against moisture and must not be used outdoors.

## Firmware
Updates install automatically between 02:00 and 04:00 local time. To postpone them, turn on the maintenance hold in the app; a hold lasts at most 30 days.
