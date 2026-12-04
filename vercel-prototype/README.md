# DEMORECO Vercel compatibility prototype

This is an isolated source snapshot. It does not change the working application
in the repository root and is not deployed.

## Separate Vercel projects

Create two Vercel projects from the same repository:

1. Frontend project root: `vercel-prototype/frontend`
2. Flask backend project root: `vercel-prototype/backend`

Set `VITE_API_BASE_URL` in the frontend project's environment to the backend's
HTTPS origin, without a trailing slash. Set `CORS_ALLOWED_ORIGINS` in the
backend project to the exact frontend origin.

## Flask backend

The backend uses the Flask `app.py` WSGI entrypoint and Python 3.12.
`requirements.txt` pins the resolved Python 3.12 dependency set and selects
the CPU-only PyTorch wheel.
The Flask frontend assets are mirrored into `backend/public/static` so Vercel
serves them from its static-file layer instead of relying on Flask's static
file handler.

For the Large Functions beta, set the project environment variable
`VERCEL_SUPPORT_LARGE_FUNCTIONS=1` for Preview and Production in Vercel Project
Settings. This is a Vercel project setting; the example in `.env.example` is
for reference only. Hobby Functions remain limited to 2 GB RAM, 1 vCPU, and
300 seconds.

Set the backend variables from `backend/.env.example` in Vercel Project
Settings. Do not copy the repository's `.env` file or put credentials in
frontend variables.

The model is loaded lazily. On Vercel, its Hugging Face cache is directed to
`/tmp/huggingface`, which is ephemeral and limited to 500 MB. A cold instance
may download the pinned model revision before the first semantic/hybrid request.
`backend/tools/memory_probe.py` reports app startup, model load, and inference
memory; run it in a Linux Python 3.12 environment to measure the deployment
runtime rather than a local Windows approximation.

The PostgreSQL pool is limited to one connection per function instance so
horizontal function scaling does not multiply the original five-connection
pool unnecessarily.

## Frontend

The frontend builds with Vite into `dist`; its rewrite serves SPA routes.
The CSP allows Supabase and Vercel origins. If using a custom backend domain,
add its exact origin to the `connect-src` policy in `frontend/vercel.json`.

No deploy, database migration, or production-data operation is part of this
prototype.
The repository workflow at `.github/workflows/vercel-prototype-verify.yml`
installs the Python 3.12 lock, measures the Linux install tree, constrains the
probe to one available CPU, exercises a cold `/tmp` model cache, runs Flask
smoke checks, and builds the Vite frontend.

## Prototype measurements

The pinned CPU-only Linux CPython 3.12 wheels resolve successfully. Their
uncompressed contents total 1.097 GiB; the backend source, movie CSV, templates,
and static assets add 26.51 MiB. The estimated function payload is 1.122 GiB
before Vercel runtime overhead. The model is not bundled; its local snapshot is
87.3 MiB and fits in Vercel's 500 MiB `/tmp`.

The app plus one model load and inference peaked at 619.8 MiB RSS on Windows
Python 3.11.3 with CPU thread limits set to one. An uncached model load took
27.04 seconds and one inference took 0.03 seconds. This is a local proxy, not a
Linux Python 3.12 measurement. WSL is unavailable on the measurement host, and
the Vercel function was not built or deployed.
