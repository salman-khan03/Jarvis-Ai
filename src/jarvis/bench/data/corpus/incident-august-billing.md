# Incident Review: Duplicate Invoices of 2 August

## Summary
Between 01:00 and 05:30 UTC the billing service charged 612 customers twice for the July invoice. The total overcharged was 87,450 euros. Every duplicate payment was refunded within three working days.

## Timeline
At 01:00 UTC the monthly invoicing job started. At 01:07 the payment provider slowed down and requests began to time out. The job treated each timeout as a failure and tried again. The finance team noticed the unusual total at 07:15 and stopped the service at 07:22.

## Cause
The retry sent a new payment request without an idempotency key, so the provider could not tell that it was the same payment. The key had been dropped by accident during a refactoring in June, and no test covered a timeout after a successful charge.

## Why it took so long
Nobody is on call for billing at night. A daily limit on the total amount charged existed, but it had been set to ten times a normal day and was never reached.

## What went well
The list of affected customers was ready within an hour because every request is written to an audit log. Refunds were made in bulk with a script that a second engineer checked line by line.

## Actions
Priyanka Desai has restored the idempotency key and added a test that simulates the timeout. The daily limit is now 1.5 times the average of the past three months. The billing service joins the normal on-call rota from September. The payment provider has been asked to send a notice when its response time doubles.

## Goodwill
Affected customers received a letter of apology and a voucher worth 25 euros. Bank fees caused by the double charge are repaid on request.
