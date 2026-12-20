"""Amazon Bedrock Converse client. Structured output via forced tool use."""
import os


class LLMError(Exception):
    """Generation failed; the message is safe to show to the user."""


class LLMNotConfigured(LLMError):
    pass


def _explain(exc):
    code = getattr(exc, "response", {}).get("Error", {}).get("Code", type(exc).__name__)
    hints = {
        "AccessDeniedException": "Bedrock access denied: enable model access for this account and allow "
                                 "bedrock:InvokeModel on the model or inference profile.",
        "ValidationException": "Bedrock rejected the request: check BEDROCK_MODEL_ID (some models need an "
                               "inference-profile ID) and AWS_REGION.",
        "ResourceNotFoundException": "Bedrock model not found in this region: check BEDROCK_MODEL_ID and AWS_REGION.",
        "ThrottlingException": "Bedrock is throttling requests: wait a moment and retry.",
        "NoCredentialsError": "No AWS credentials found: set AWS_PROFILE or an IAM role.",
    }
    return hints.get(code, f"Bedrock call failed ({code}).")


class BedrockClient:
    def __init__(self, model_id=None, region=None, max_tokens=900, client=None):
        self.model_id = model_id or os.environ.get("BEDROCK_MODEL_ID")
        self.region = region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        self.max_tokens = max_tokens
        if not self.model_id:
            raise LLMNotConfigured("LLM not configured: set BEDROCK_MODEL_ID (and AWS_REGION, AWS credentials).")
        if client is None:
            import boto3
            from botocore.config import Config
            client = boto3.client(
                "bedrock-runtime", region_name=self.region,
                config=Config(retries={"max_attempts": 3, "mode": "standard"},
                              connect_timeout=10, read_timeout=60))
        self.client = client

    def converse(self, system, user_text, tool):
        """Send one prompt, force the model to call `tool`, return the tool input as a dict."""
        try:
            resp = self.client.converse(
                modelId=self.model_id,
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": user_text}]}],
                inferenceConfig={"maxTokens": self.max_tokens, "temperature": 0.0},
                toolConfig={"tools": [{"toolSpec": tool}],
                            "toolChoice": {"tool": {"name": tool["name"]}}},
            )
        except Exception as e:
            raise LLMError(_explain(e)) from e
        for block in resp.get("output", {}).get("message", {}).get("content", []):
            if "toolUse" in block:
                return block["toolUse"]["input"]
        raise LLMError("The model returned no structured answer.")


if __name__ == "__main__":
    # Smoke test with synthetic text only (no dataset content): python -m src.llm
    tool = {"name": "ping", "description": "Reply with ok.",
            "inputSchema": {"json": {"type": "object", "properties": {"ok": {"type": "boolean"}},
                                     "required": ["ok"]}}}
    print(BedrockClient().converse("Call the tool.", "Say ok.", tool))
