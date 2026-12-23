# Phase 11.8.12 — SSL / TLS Acquisition Limitation Report

- **Affected URL:** `https://financialservices.gov.in/pradhan-mantri-mudra-yojana-pmmy`
- **Observed Error (`logs/verity_backend.err.log` lines 5, 27, 52):**
  `httpx.ConnectError: [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1007)`
- **Assessment:** The target `.gov.in` endpoint failed standard TLS chain verification against the local `certifi` / OpenSSL CA bundle (typically caused by an incomplete intermediate CA chain sent by the server).
- **Safety Posture Preserved:** Verity AI properly rejected the unverified TLS connection instead of disabling `verify=False`, and continued using the other 2 TLS-verified official candidates (`msme.maharashtra.gov.in` and `s3waas.gov.in`).
- **Safe Future Remediation Options (Non-Insecure):**
  1. Update `certifi` / configure `SSL_CERT_FILE` with an explicitly verified India CCA / NIC intermediate certificate bundle.
  2. Never disable TLS verification (`verify=False`) or bypass SSRF/domain checks.
