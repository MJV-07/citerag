# API Authentication

All API requests are authenticated with a bearer token sent in the Authorization header.

- Tokens are created in the dashboard on the API keys page.
- Each key can be scoped to read-only or read-write access.
- Keys that have not been used for 180 days are disabled automatically.
- Requests that use a missing or invalid key receive an HTTP 401 response.
- Requests that use a valid key without the required scope receive an HTTP 403 response.
