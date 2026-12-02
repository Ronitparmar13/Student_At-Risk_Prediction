import base64
import json
import smtplib
import socket
import urllib.error
import urllib.parse
import urllib.request
from email.message import EmailMessage


TOKEN_URL = "https://oauth2.googleapis.com/token"
SEND_URL = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"


def build_gmail_draft_url(recipient, subject, body):
    """Create a pre-filled Gmail compose URL without account credentials."""
    recipient = recipient.strip()
    subject = subject.strip()
    return (
        "https://mail.google.com/mail/?view=cm&fs=1"
        f"&to={urllib.parse.quote(recipient, safe='')}"
        f"&su={urllib.parse.quote(subject, safe='')}"
        f"&body={urllib.parse.quote(body, safe='')}"
    )


class IPv4SMTP(smtplib.SMTP):
    """Use IPv4 for SMTP servers that close IPv6 connections in this environment."""

    def _get_socket(self, host, port, timeout):
        address = socket.getaddrinfo(
            host,
            port,
            family=socket.AF_INET,
            type=socket.SOCK_STREAM,
        )[0]
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect(address[4])
        return sock


def _request_json(request, service):
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        try:
            payload = json.loads(exc.read().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            payload = {}

        details = payload.get("error", {})
        if isinstance(details, dict):
            description = details.get("message", "")
        else:
            description = payload.get("error_description", "") or str(details)
        suffix = f": {description}" if description else ""
        raise RuntimeError(
            f"Google {service} request failed (HTTP {exc.code}){suffix}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not connect to Google's {service} service.") from exc


def send_gmail_api_email(
    recipient, subject, body, client_id, client_secret, refresh_token, sender
):
    token_request = urllib.request.Request(
        TOKEN_URL,
        data=urllib.parse.urlencode(
            {
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            }
        ).encode("ascii"),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    token_response = _request_json(token_request, "OAuth token")
    access_token = token_response.get("access_token")
    if not access_token:
        raise RuntimeError("Google OAuth response did not include an access token.")

    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)
    encoded_message = base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")

    send_request = urllib.request.Request(
        SEND_URL,
        data=json.dumps({"raw": encoded_message}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    _request_json(send_request, "Gmail send")


def send_smtp_email(recipient, subject, body, host, port, username, password, sender):
    """Send email through SMTP as a fallback for existing SMTP configurations."""
    if not all([host, port, username, password, sender]):
        raise RuntimeError("SMTP configuration is incomplete.")

    try:
        smtp_port = int(port)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("SMTP_PORT must be a valid port number.") from exc

    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)

    try:
        if smtp_port == 465:
            smtp = smtplib.SMTP_SSL(host, smtp_port, timeout=30)
            with smtp:
                smtp.login(username, password)
                smtp.send_message(message)
        else:
            smtp = IPv4SMTP(host, smtp_port, timeout=30)
            with smtp:
                smtp.ehlo()
                smtp.starttls()
                smtp.ehlo()
                smtp.login(username, password)
                smtp.send_message(message)
    except smtplib.SMTPAuthenticationError as exc:
        raise RuntimeError(
            "SMTP authentication failed. Check the SMTP username and app password."
        ) from exc
    except smtplib.SMTPServerDisconnected as exc:
        raise RuntimeError(
            "Gmail closed the SMTP connection. Check SMTP_HOST= smtp.gmail.com, "
            "SMTP_PORT=587, enable 2-Step Verification, and use a new Gmail "
            "16-character app password."
        ) from exc
    except smtplib.SMTPException as exc:
        raise RuntimeError(f"SMTP send failed: {exc}") from exc
    except (socket.timeout, TimeoutError, ConnectionError, OSError) as exc:
        raise RuntimeError(
            f"Could not connect to the SMTP server: {exc}"
        ) from exc
