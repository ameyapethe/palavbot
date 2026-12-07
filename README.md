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
> - **Do not run** the `Deploy` GitHub Actions workflow from this repo.
> - **Do not merge** new feature work into `main` here — open PRs
>   against the palav app repo instead.
> - The AWS stacks `palavbot-test` / `palavbot-prod` are **to be torn
>   down** via the Teardown workflow (see below). The `ApiUrl`s they
>   expose are no longer called by any frontend.
> - The Cognito pools referenced in `docs/FRONTEND_INTEGRATION.md` are
>   externally managed and left in place; the frontend integration guide
>   itself is superseded by the palav app's own in-repo docs.
>
> This repo is archived-in-place for history. All files below describe
> the former, stand-alone backend as it existed before the retirement.

## Tearing down the old AWS environment

Use the manual **Teardown** GitHub Actions workflow to remove the old
`palavbot-test` and `palavbot-prod` AWS environments after the palav app
repo is fully serving traffic.

Actions → **Teardown** → Run workflow:

1. `target`: `test` (run this first), then re-run with `prod`.
2. `confirm_teardown`: type exactly `DELETE palavbot-test` (or
   `DELETE palavbot-prod`). The workflow refuses any other value.
3. For `prod`, the `prod` GitHub Environment's required-reviewers gate
   still applies — approve the deployment review.

The workflow deletes the CloudFormation stack (API Gateway, Lambda, log
groups) and the ECR repo (after emptying it). It intentionally leaves
`/palavbot/openai_api_key` in SSM, because it's shared between `test`
and `prod`; delete it manually after both environments are gone.

The old **Deploy** workflow still exists but now has no auto-triggers
and requires typing a deprecation acknowledgement string — it is gated,
not removed, so emergency re-deploys during cutover are still possible.

---

## Former scope (historical)

Palavbot was an educational chatbot for an NGO: a FastAPI backend doing
retrieval-augmented generation (FAISS + OpenAI `gpt-4o-mini`) over a
curated corpus of breastfeeding / maternal-health sources, deployed as
a Lambda container behind API Gateway, with JWT auth from an
externally-managed Cognito User Pool. That service has been retired;
the equivalent chatbot now runs inside the palav app on AWS Bedrock.

Key files (for archaeology):

- `app.py` — FastAPI entrypoint (`/chat`, `/healthz`).
- `palav/retrieval.py` — index build + retrieval + answer generation.
- `build_index.py` — FAISS index builder run in CI.
- `template.yaml` — SAM/CloudFormation stack.
- `.github/workflows/deploy.yml` — CI/CD (do not re-run).
- `docs/FRONTEND_INTEGRATION.md` — former frontend integration guide.

For anything you would have filed here — bugs, features, access
requests, CORS changes — use the **palav app** repo instead.
