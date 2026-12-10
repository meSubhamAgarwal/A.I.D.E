"""Gmail over IMAP. Reads unread mail and saves DRAFTS only. AIDE never sends."""
import imaplib, email, os, time
from email.header import decode_header, make_header
from email.message import EmailMessage

_last_ids = []

def _conn(cfg):
    c = cfg["email"]
    addr = os.environ.get("AIDE_EMAIL_ADDRESS") or c.get("address", "")
    pw = os.environ.get("AIDE_EMAIL_PASSWORD")
    if not addr or not pw:
        raise RuntimeError("Email isn't set up yet. Set AIDE_EMAIL_ADDRESS and AIDE_EMAIL_PASSWORD in .env.")
    m = imaplib.IMAP4_SSL(c["imap_host"])
    m.login(addr, pw)
    return m

def _h(v):
    return str(make_header(decode_header(v or "")))

def check(cfg, limit=5):
    global _last_ids
    m = _conn(cfg)
    m.select("INBOX", readonly=True)
    ids = m.search(None, "UNSEEN")[1][0].split()
    _last_ids = ids[-limit:][::-1]
    if not ids:
        m.logout()
        return "No unread emails."
    lines = []
    for n, i in enumerate(_last_ids, 1):
        raw = m.fetch(i, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT)])")[1][0][1]
        h = email.message_from_bytes(raw)
        lines.append(f"{n}. {_h(h['From']).split('<')[0].strip() or 'Unknown'}: {_h(h['Subject']) or '(no subject)'}")
    m.logout()
    return f"You have {len(ids)} unread. Latest: " + "; ".join(lines) + ". Say 'read email 1' to hear one."

def read(cfg, n):
    if not _last_ids or not 1 <= n <= len(_last_ids):
        return "Ask me to check your emails first, then pick a number."
    m = _conn(cfg)
    m.select("INBOX", readonly=True)
    msg = email.message_from_bytes(m.fetch(_last_ids[n - 1], "(BODY.PEEK[])")[1][0][1])
    m.logout()
    body = ""
    for part in msg.walk():
        if part.get_content_type() == "text/plain":
            body = part.get_payload(decode=True).decode(part.get_content_charset() or "utf-8", "ignore")
            break
    return f"From {_h(msg['From'])}. Subject: {_h(msg['Subject'])}. " + (body.strip()[:1200] or "No text content.")

def draft(cfg, to, subject, body):
    addr = cfg["contacts"].get(to.lower(), to)
    if "@" not in addr:
        return f"I don't have an address for {to}. Add it under [contacts] in config.toml, or give me the full address."
    msg = EmailMessage()
    sender = os.environ.get("AIDE_EMAIL_ADDRESS") or cfg["email"].get("address", "")
    msg["From"], msg["To"], msg["Subject"] = sender, addr, subject
    msg.set_content(body)
    m = _conn(cfg)
    m.append(cfg["email"]["drafts_folder"], "\\Draft", imaplib.Time2Internaldate(time.time()), msg.as_bytes())
    m.logout()
    return f"Draft saved for {addr}. Review it in Gmail when you're ready; I haven't sent anything."
