"""SMS alert senders. Credentials are read from environment variables named in the config,
never stored in the code. Sending happens on a background thread so video analysis never waits.

Providers
- console : prints the message (default, for demos)
- twilio  : https://www.twilio.com  (env: TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER)
- fast2sms: https://www.fast2sms.com (env: FAST2SMS_API_KEY; Indian numbers, 10 digits)
Check each provider's current API docs before going live; their request formats can change.
"""
from __future__ import annotations

import logging
import os
import threading

import requests

log = logging.getLogger("crowdsafe.alerts")


class ConsoleSender:
    name = "console"

    def send(self, to: list[str], message: str) -> bool:
        log.warning("SMS to %s: %s", ", ".join(to), message)
        return True


class TwilioSender:
    name = "twilio"

    def __init__(self, cfg: dict):
        self.sid = os.environ.get(cfg.get("account_sid_env", "TWILIO_ACCOUNT_SID"), "")
        self.token = os.environ.get(cfg.get("auth_token_env", "TWILIO_AUTH_TOKEN"), "")
        self.sender = os.environ.get(cfg.get("from_number_env", "TWILIO_FROM_NUMBER"), "")
        if not (self.sid and self.token and self.sender):
            raise RuntimeError("Twilio credentials missing: set the environment variables named in the config")

    def send(self, to, message):
        url = f"https://api.twilio.com/2010-04-01/Accounts/{self.sid}/Messages.json"
        ok = True
        for number in to:
            r = requests.post(url, data={"From": self.sender, "To": number, "Body": message},
                              auth=(self.sid, self.token), timeout=15)
            if r.status_code >= 300:
                log.error("Twilio error %s: %s", r.status_code, r.text[:200])
                ok = False
        return ok


class Fast2SMSSender:
    name = "fast2sms"

    def __init__(self, cfg: dict):
        self.key = os.environ.get(cfg.get("api_key_env", "FAST2SMS_API_KEY"), "")
        if not self.key:
            raise RuntimeError("FAST2SMS_API_KEY is not set")

    def send(self, to, message):
        numbers = ",".join(n.replace("+91", "").replace(" ", "") for n in to)
        r = requests.post("https://www.fast2sms.com/dev/bulkV2", headers={"authorization": self.key},
                          json={"route": "q", "message": message, "language": "english", "flash": 0, "numbers": numbers},
                          timeout=15)
        if r.status_code >= 300:
            log.error("Fast2SMS error %s: %s", r.status_code, r.text[:200])
            return False
        return True


def make_sender(alert_cfg: dict):
    provider = alert_cfg.get("provider", "console")
    try:
        if provider == "twilio":
            return TwilioSender(alert_cfg.get("twilio", {}))
        if provider == "fast2sms":
            return Fast2SMSSender(alert_cfg.get("fast2sms", {}))
    except RuntimeError as e:
        log.error("%s. Falling back to console alerts.", e)
    return ConsoleSender()


class AlertDispatcher:
    def __init__(self, alert_cfg: dict):
        self.enabled = alert_cfg.get("enabled", True)
        self.to = alert_cfg.get("recipients", [])
        self.sender = make_sender(alert_cfg)

    def dispatch(self, event: dict, on_done=None):
        if not self.enabled:
            return

        def _run():
            try:
                ok = self.sender.send(self.to, event["message"])
            except Exception as e:  # network errors must never stop monitoring
                log.error("Alert sending failed: %s", e)
                ok = False
            if on_done:
                on_done(event, ok)

        threading.Thread(target=_run, daemon=True).start()
