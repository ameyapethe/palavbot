# RETIRED

**THIS HAS BEEN RETIRED IN LIVE ENVIRONMENT AND MOVED IN-APP, NOW RUNNING ON AWS BEDROCK IN THE PALAV APP REPO.**

The stand-alone palavbot service (FastAPI + OpenAI + FAISS, Lambda +
API Gateway) is no longer running. The chatbot has been reimplemented
inside the palav app itself, backed by AWS Bedrock. Do not deploy from
this repository; file issues and open pull requests in the palav app
repo instead.

See `README.md` for details and for the Teardown workflow that removes
the old AWS stacks.
