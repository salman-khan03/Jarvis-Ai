# Halden AX-310 Environmental Gateway: User Manual

The AX-310 collects readings from up to 128 wireless probes and forwards them to the Halden cloud. It is designed for warehouses, cold stores and outdoor sites.

## Installation
Mount the gateway on a wall or pole at least 3 metres above the ground using the steel bracket. Power it over Ethernet from an 802.3at switch; there is no separate adapter. The status light turns amber while the unit starts and solid green after about 90 seconds. In open space probes may be as far as 400 metres away.

## Joining probes
Open the web console, choose Add probes, and scan the code printed on each probe. Up to 20 probes can be added in one batch. Each probe reports every five minutes by default; the interval can be shortened to 30 seconds for probes on external power.

## Power loss
The AX-310 contains a lithium backup cell that keeps it running for six hours after the mains fail. During an outage it sends alerts over its cellular modem if a SIM card is fitted. The backup cell should be replaced every four years by a qualified technician.

## Status codes
E-14 means the gateway cannot reach the time server; check that outbound UDP port 123 is open. E-27 means the backup cell no longer holds a charge. E-35 means the antenna is disconnected or damaged; switch the unit off before inspecting the connector.

## Factory reset
A reset can only be started from the web console by an administrator, under Settings, Danger zone. It needs the serial number typed in full as confirmation. There is no reset button on the case, to prevent tampering in public places.

## Care
The case is rated IP66 and may be cleaned with a low-pressure hose. The operating range is minus 40 to 60 degrees Celsius. Check the bracket bolts for corrosion once a year, or twice a year within five kilometres of the sea.

## Firmware
Updates are never installed automatically. An administrator approves each release in the web console, and the previous version is kept so the unit can be rolled back within 14 days.
