# palavbot

> # ⚠️ DEPRECATED — DO NOT DEPLOY ⚠️
>
> **THIS HAS BEEN DEPRECATED IN LIVE ENVIRONMENT AND MOVED TO PALAV APP REPO.**
>
> This repository is no longer the source of truth for the production
> palavbot service. Active development, deployments, and operations have
> moved to the **palav app** repository.
>
> - **Do not run** the `Deploy` GitHub Actions workflow from this repo.
> - **Do not merge** new feature work into `main` here — open PRs against
>   the palav app repo instead.
> - The AWS stacks `palavbot-test` / `palavbot-prod` previously deployed
>   from this repo are retained for reference only and will be retired.
>
> This repo is archived-in-place for history. All files below describe
> the former, stand-alone backend as it existed before the migration.

---

## Former scope (historical)

Palavbot was an educational chatbot for an NGO: a FastAPI backend doing
retrieval-augmented generation (FAISS + OpenAI `gpt-4o-mini`) over a
curated corpus of breastfeeding / maternal-health sources, deployed as
a Lambda container behind API Gateway, with JWT auth from an
externally-managed Cognito User Pool.

Key files (for archaeology):

- `app.py` — FastAPI entrypoint (`/chat`, `/healthz`).
- `palav/retrieval.py` — index build + retrieval + answer generation.
- `build_index.py` — FAISS index builder run in CI.
- `template.yaml` — SAM/CloudFormation stack.
- `.github/workflows/deploy.yml` — CI/CD (do not re-run).
- `docs/FRONTEND_INTEGRATION.md` — former frontend integration guide.

For anything you would have filed here — bugs, features, access
requests, CORS changes — use the **palav app** repo instead.
