# Webhooks

Webhooks notify your application when events happen in your workspace.

- Deliveries are signed with an HMAC-SHA256 signature in the X-Nimbus-Signature header.
- Failed deliveries are retried up to 8 times with exponential backoff over 24 hours.
- Endpoints that fail continuously for 7 days are disabled automatically.
- Webhook payloads are limited to 256 KB.
