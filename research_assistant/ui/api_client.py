"""Small HTTP client for the ResearchIQ backend. It holds no API credentials."""

import os
from urllib.parse import urlsplit

import httpx

DEFAULT_URL = "http://127.0.0.1:8000"

MESSAGES = {
    "provider_not_configured": "Configure the selected provider and model in the backend, then try again.",
    "provider_rate": "The provider reached its rate limit. Wait before trying again.",
    "provider_quota": "The selected provider reported an exhausted quota.",
    "provider_timeout": "The model provider timed out. Try again when it is available.",
    "provider_auth": "The provider rejected the backend configuration. Check credentials on the backend.",
    "provider_model": "The selected model is unavailable for this provider or account.",
    "provider_network": "The backend could not connect to the selected provider.",
    "provider_server": "The selected provider is temporarily unavailable.",
    "provider_request": "The provider could not process this request with the selected model.",
    "document_not_found": "A selected document is no longer indexed. Refresh the library and try again.",
    "invalid_report": "The provider did not return a valid cited report. The result was withheld.",
    "insufficient_report_evidence": "A selected paper has no searchable passage within the report budget.",
    "invalid_request": "Check your inputs, including the selected papers and retrieval settings.",
    "invalid_retrieval": "Check the top-k and candidate count.",
    "benchmark_unavailable": "No saved benchmark results are available on the backend.",
    "too_large": "The upload exceeded a backend size limit. Try a smaller file or batch.",
    "unsupported_type": "Choose a PDF file.",
    "invalid_pdf": "The backend could not validate this PDF. It may be invalid or corrupted.",
    "ocr_required": "The PDF contains scanned pages that need OCR.",
    "empty": "The PDF was empty.",
    "encrypted": "The PDF is encrypted. Upload an unlocked copy.",
    "no_text": "The PDF has no searchable text.",
    "index_failed": "The backend could not index the PDF.",
}


class APIError(Exception):
    def __init__(self, message, *, status=None, code=None, file=None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.file = file


def backend_url():
    return os.getenv("RESEARCHIQ_API_URL", DEFAULT_URL).rstrip("/")


def request(method, path, **kwargs):
    url = backend_url()
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError
        timeout = httpx.Timeout(120, connect=4)
        with httpx.Client(base_url=url, timeout=timeout, trust_env=False) as client:
            result = client.request(method, path, **kwargs)
    except httpx.TimeoutException:
        raise APIError("The backend request timed out. Check the API before trying again.") from None
    except (httpx.HTTPError, ValueError):
        raise APIError("Could not reach the backend. Check that the API is running and the URL is correct.") from None

    if result.status_code == 204:
        return None
    try:
        data = result.json()
    except ValueError:
        data = None
    if not result.is_success:
        error = data.get("error", {}) if isinstance(data, dict) else {}
        error = error if isinstance(error, dict) else {}
        code = error.get("code")
        generic = {
            400: "The backend could not read the request.",
            404: "The requested resource is unavailable.",
            413: MESSAGES["too_large"],
            429: MESSAGES["provider_rate"],
            504: MESSAGES["provider_timeout"],
        }
        raise APIError(
            MESSAGES.get(code, generic.get(result.status_code, "The backend could not complete this request.")),
            status=result.status_code, code=code, file=error.get("file"),
        )
    if data is None:
        raise APIError("The backend returned an unreadable response.")
    return data


def upload_pdfs(files):
    return request("POST", "/documents/upload", files=[
        ("files", (file.name, file.getvalue(), "application/pdf")) for file in files
    ])
