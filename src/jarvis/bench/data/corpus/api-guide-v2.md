# Halden Cloud API, Version 2

Version 2 is the current interface and is recommended for all new projects.

## Authentication
Exchange your client id and secret for a bearer token at /oauth/token. A token lasts 45 minutes and cannot be extended; request a new one instead. Tokens carry scopes such as readings:read and alerts:write, and a missing scope returns status 403.

## Limits
Each client may make 600 requests a minute, with short bursts of up to 50 a second. Status 429 includes a Retry-After header holding the number of seconds to wait.

## Reading data
GET /v2/readings returns readings for up to 25 probes at a time, newest first. Follow the next_cursor value to get the next page; a cursor stops working after 24 hours. All times are in UTC in ISO 8601 form.

## Alerts
Create, change and delete alert rules under /v2/alerts. A rule may have at most eight conditions. Set dry_run to true to see how often a rule would have fired during the past week.

## Webhooks
Undelivered webhooks are repeated with growing delays for up to 72 hours. Every body is signed with HMAC-SHA256 in the Halden-Signature header; compare it in constant time and refuse messages older than five minutes.

## Errors
Failures return JSON with a code, a message and a trace_id. Quote the trace_id when you contact support. The code probe_in_transit replaces the old 409 text.

## Exports
POST /v2/exports starts a background job that can cover up to two years and writes Parquet or CSV. Poll the job or subscribe to export.finished. Files are kept for seven days.

## Deleting data
DELETE /v2/readings removes a date range permanently. The request must carry the header Halden-Confirm: erase, and the removal completes within 24 hours.

## Client libraries
Official libraries exist for Python, TypeScript and Go. Community packages for Rust and Ruby are listed in the developer forum but are not supported.
