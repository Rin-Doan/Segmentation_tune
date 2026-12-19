"""Send a plain-text email notification: Spark runs only (run_training.sh / run_landmarks.sh, which always run -s; the
cluster (-c) never sends one).

Reads SMTP_EMAIL / SMTP_APP_PASSWORD / NOTIFY_EMAIL from the environment
(~/.config/spark-notify/.env). SMTP_APP_PASSWORD is a Gmail app password,
so this assumes SMTP_EMAIL is a gmail.com account -- swap the host/port
below if that's not the case.
"""

import os
import smtplib
from email.message import EmailMessage


def send_email(subject: str, body: str) -> None:
    sender = os.environ["SMTP_EMAIL"]
    password = os.environ["SMTP_APP_PASSWORD"]
    recipient = os.environ["NOTIFY_EMAIL"]

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content(body)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(sender, password)
        smtp.send_message(msg)
