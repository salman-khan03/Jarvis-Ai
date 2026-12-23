# Halden Cloud API, Version 1 (legacy)

Version 1 remains available for existing integrations until 30 September 2032. New projects should use version 2.

## Authentication
Send your key in the X-Halden-Key header. Keys do not expire, but they can be revoked from the account page. Each account may hold two keys at once so that one can be rotated without downtime.

## Limits
Each key may make 60 requests a minute. Going over the limit returns status 429 with no hint about when to retry, so wait a full minute.

## Reading data
GET /v1/readings returns readings for one probe, oldest first. Pages are chosen with the page and per_page parameters, and per_page cannot exceed 100. Times are given in the local time zone of the gateway, without an offset, which is a common source of mistakes around clock changes.

## Alerts
Alert rules are read-only in this version. Use the web console to change them.

## Webhooks
Webhooks are sent once and never repeated. The body is not signed, so restrict your endpoint to the published address range 198.51.100.0/24.

## Errors
Failures return a plain-text message. Status 409 means the probe is being moved between gateways; try again after a few seconds. Status 422 means a date could not be parsed.

## Exports
POST /v1/export builds a CSV file covering at most 31 days. The download link is valid for one hour.

## Deleting data
Readings cannot be deleted through version 1. Write to support with the probe number and the date range, and allow five working days.

## Client libraries
Only the Python library, halden-client 0.9, supports this version. It receives security fixes but no new features.
