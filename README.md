# palavbot

> # ⚠️ RETIRED — DO NOT DEPLOY ⚠️
>
> **THIS HAS BEEN RETIRED IN LIVE ENVIRONMENT AND MOVED IN-APP, NOW RUNNING ON AWS BEDROCK IN THE PALAV APP REPO.**
>
> The stand-alone palavbot service described in this repository (FastAPI
> + OpenAI `gpt-4o-mini` + FAISS, deployed as a Lambda container behind
> API Gateway) is **no longer running**. The chatbot has been
> reimplemented **inside the palav app itself**, backed by **AWS
> Bedrock** instead of OpenAI. There is no longer a separate palavbot
> backend to deploy, call, or point a frontend at.
>
 - **Do not merge** new work into `main` here — open PRs against the
>   palav app repo instead.
> - The AWS stacks `palavbot-test` / `palavbot-prod` and their ECR
>   repositories have been **torn down**; the `ApiUrl`s they used to
>   expose no longer resolve.
> - All CI/CD and deploy pipelines have been removed. There is no way
>   to deploy from this repository anymore.
> - The Cognito pools referenced in the old frontend-integration guide
>   (now `archived/docs/FRONTEND_INTEGRATION.md`) are externally managed
>   and left in place; that guide is superseded by the palav app's own
>   in-repo docs.
>
> All former source lives under `archived/` for history.

---

## Former scope (historical)

Palavbot was an educational chatbot for an NGO: a FastAPI backend doing
retrieval-augmented generation (FAISS + OpenAI `gpt-4o-mini`) over a
curated corpus of breastfeeding / maternal-health sources, deployed as
a Lambda container behind API Gateway, with JWT auth from an
externally-managed Cognito User Pool. That service has been retired;
the equivalent chatbot now runs inside the palav app on AWS Bedrock.

Key files, for archaeology (all under `archived/`):

- `archived/app.py` — FastAPI entrypoint (`/chat`, `/healthz`).
- `archived/palav/retrieval.py` — index build + retrieval + answer generation.
- `archived/build_index.py` — FAISS index builder.
- `archived/template.yaml` — the former SAM/CloudFormation stack.
- `archived/docs/FRONTEND_INTEGRATION.md` — former frontend integration guide.

For anything you would have filed here — bugs, features, access
requests, CORS changes — use the **palav app** repo instead.
