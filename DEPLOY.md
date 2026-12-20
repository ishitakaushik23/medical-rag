# Running and deploying

1. Local: `pip install -r requirements.txt`, `python -m src.build_index`, `streamlit run app.py`.
2. Bedrock: enable model access in the Bedrock console, put the model or inference-profile ID in `.env`,
   attach `deploy/iam-policy.json` (fill the placeholders), then check with `python -m src.llm`.
3. Docker: `docker compose up --build` (binds to localhost; data and artifacts are mounted, never copied in).
4. Sharing: the dataset licence is non-commercial and no-derivatives. Do not host the app publicly with real
   images or reports. Use SSH port-forwarding or an authenticated private host, or record a demo video.
5. Lambda (once you have an account): install SAM CLI and Docker, run `sam build` then `sam deploy --guided`.
   The image contains derived licensed data: keep it in a private ECR repository, and protect the API
   (for example with an API key or IAM auth) before sharing the URL.
