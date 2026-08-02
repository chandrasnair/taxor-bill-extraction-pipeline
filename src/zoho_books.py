"""Minimal Zoho Books client: OAuth token refresh + push an expense.

One-time setup (~5 min):
1. Go to https://api-console.zoho.in (use .com if your org isn't in India)
   and register a "Self Client".
2. Under Generate Code, request scope ZohoBooks.fullaccess.all and generate
   a grant token (valid for a few minutes).
3. Exchange it once for a refresh token:
   curl -X POST https://accounts.zoho.in/oauth/v2/token \
     -d "code=<grant_token>" \
     -d "client_id=<CLIENT_ID>" \
     -d "client_secret=<CLIENT_SECRET>" \
     -d "redirect_uri=<REDIRECT_URI_YOU_REGISTERED>" \
     -d "grant_type=authorization_code"
   The response's refresh_token does not expire until revoked - save it.
4. Put CLIENT_ID, CLIENT_SECRET, REFRESH_TOKEN, and ORGANIZATION_ID
   (visible in Zoho Books under Settings > Organization) into .env.
"""
import os
import time
import requests


class ZohoBooksClient:
    def __init__(self, domain: str = "in"):
        self.domain = domain  # "in" for India, "com" for US/global, etc.
        self.client_id = os.getenv("ZOHO_CLIENT_ID")
        self.client_secret = os.getenv("ZOHO_CLIENT_SECRET")
        self.refresh_token = os.getenv("ZOHO_REFRESH_TOKEN")
        self.organization_id = os.getenv("ZOHO_ORGANIZATION_ID")
        self._access_token = None
        self._token_expiry = 0

        missing = [n for n, v in [
            ("ZOHO_CLIENT_ID", self.client_id),
            ("ZOHO_CLIENT_SECRET", self.client_secret),
            ("ZOHO_REFRESH_TOKEN", self.refresh_token),
            ("ZOHO_ORGANIZATION_ID", self.organization_id),
        ] if not v]
        if missing:
            raise ValueError(f"Missing Zoho Books env vars: {', '.join(missing)}")

    def _get_access_token(self) -> str:
        if self._access_token and time.time() < self._token_expiry:
            return self._access_token

        url = f"https://accounts.zoho.{self.domain}/oauth/v2/token"
        params = {
            "refresh_token": self.refresh_token,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "grant_type": "refresh_token",
        }
        resp = requests.post(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        self._access_token = data["access_token"]
        self._token_expiry = time.time() + data.get("expires_in", 3600) - 60  # refresh a bit early
        return self._access_token

    def push_expense(self, bill_data) -> dict:
        """Create an expense entry in Zoho Books from an extracted bill.
        Uses /expenses since these are receipts, not vendor invoices with
        payment terms - switch to /bills if your use case needs the full
        vendor-bill workflow instead."""
        token = self._get_access_token()
        url = f"https://www.zohoapis.{self.domain}/books/v3/expenses"
        headers = {"Authorization": f"Zoho-oauthtoken {token}"}
        params = {"organization_id": self.organization_id}
        payload = {
            "account_id": os.getenv("ZOHO_EXPENSE_ACCOUNT_ID", ""),
            "date": bill_data.date,
            "amount": bill_data.amount,
            "vendor_name": bill_data.vendor_name,
            "description": (
                f"Auto-extracted via {bill_data.model_used} "
                f"(confidence {bill_data.confidence:.2f}). {bill_data.notes or ''}"
            ).strip(),
            "reference_number": bill_data.bill_number or "",
        }
        if bill_data.tax_amount:
            payload["tax_amount"] = bill_data.tax_amount

        resp = requests.post(url, headers=headers, params=params, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()
