# Incident Review: Ingestion Outage of 11 March

## Summary
For 3 hours and 12 minutes the Halden cloud accepted no new readings from gateways in Europe. No stored data was lost, because gateways and probes kept their readings and sent them later. About 4,100 customers were affected.

## Timeline
At 06:48 UTC an engineer applied a routine certificate change to the message broker. At 06:55 the first gateways failed to connect. The on-call engineer was paged at 07:21, after a customer had phoned. The change was undone at 09:40 and the backlog cleared by 10:00.

## Cause
The new certificate was issued by an intermediate authority that older gateway firmware does not trust. The test environment only contained gateways with recent firmware, so the problem did not appear before release.

## Why it took so long
The alert on incoming message volume compared traffic with the previous hour rather than the same hour of the previous week, so a slow morning looked normal. The runbook for the broker pointed to a dashboard that had been removed in January.

## What went well
Local buffering in the field worked as designed. Support published a notice within ten minutes of the page and updated it every half hour.

## Actions
Ingrid Solheim will add three gateways with old firmware to the test environment. Tomasz Wrona will rewrite the traffic alert to use a weekly baseline. Certificate changes will in future go to one percent of brokers for a day before the rest. The runbooks will be reviewed every quarter.

## Credits
Customers on the Professional plan receive ten percent of their monthly fee back automatically. Customers on the Starter plan can ask for the same credit until the end of April.
