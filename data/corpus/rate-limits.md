# API Rate Limits

Every API key is subject to a per-minute request limit that depends on the plan.

- The Free plan allows 60 requests per minute.
- The Pro plan allows 600 requests per minute, with a burst allowance of twice that rate for up to 10 seconds.
- Enterprise limits are set per contract.
- Requests over the limit receive an HTTP 429 response that includes a Retry-After header.
- Clients should retry with exponential backoff and jitter instead of retrying immediately.
