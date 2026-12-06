"""
generate_data.py — synthetic loan-application journeys for the drop-off benchmark.

SYNTHETIC BENCHMARK. Every session, event name, screen, brand ("FauxLoan") and number
here is invented. Nothing comes from a real bank, app, user or log.

For each session we produce:
  * a clickstream (one line of text: timestamped events, SDK-style names), and
  * the last app screen the user saw, rendered as HTML with Playwright (512 px wide),
  * a drop-off reason label (9 classes).

The two modalities are built to be *partly* redundant and *partly* complementary,
and both are noisy, so no single modality solves the task:
  - some reasons are mainly visible on screen (fee row, permission dialog),
  - some mainly in the log (slow load times, idle gaps, repeated OTP failures),
  - each modality independently loses its cue part of the time
    (screenshot captured one step early, cue scrolled off, tracking events lost),
  - decoy cues from other classes are injected into both modalities,
  - ~5% of labels are flipped (annotation noise).
All noise flags are saved per session so error analysis can slice on them.

Usage:
    python generate_data.py --n 1500 --out data
    python generate_data.py --n 50 --out data_small   # quick test
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Labels and journey definition
# ---------------------------------------------------------------------------
REASONS = [
    "otp_failure",
    "doc_upload_confusion",
    "fee_shown_late",
    "form_validation_error",
    "slow_page",
    "rate_too_high",
    "ineligible_rejection",
    "session_timeout",
    "privacy_consent_concern",
]

STEPS = [
    "welcome",
    "eligibility",
    "personal_details",
    "otp_verify",
    "employment_income",
    "document_upload",
    "consent_permissions",
    "offer",
    "review_summary",
]

# Where in the journey each reason causes abandonment.
ABANDON_STEPS = {
    "otp_failure": ["otp_verify"],
    "doc_upload_confusion": ["document_upload"],
    "fee_shown_late": ["review_summary"],
    "form_validation_error": ["personal_details", "employment_income"],
    "slow_page": ["eligibility", "employment_income", "document_upload", "offer", "review_summary"],
    "rate_too_high": ["offer"],
    "ineligible_rejection": ["offer"],
    "session_timeout": ["personal_details", "otp_verify", "employment_income", "document_upload", "offer"],
    "privacy_consent_concern": ["consent_permissions"],
}

# Noise configuration (probabilities). Kept in one place so the README can cite them.
NOISE = {
    "img_prev_step": 0.20,     # screenshot captured one step early -> no cue on screen
    "img_cue_hidden": 0.15,    # right screen, but cue scrolled off / not rendered
    "img_decoy": 0.12,         # visual cue of another class added
    "txt_cue_dropped": 0.22,   # tracking lost the cue events
    "txt_event_drop": 0.08,    # each ordinary event independently dropped
    "txt_decoy": 0.15,         # one cue-like event from another class injected
    "label_flip": 0.05,        # annotation noise
}


@dataclass
class Session:
    session_id: str
    label: str            # possibly noisy label (what a model is trained/evaluated on)
    true_reason: str      # generating reason (for error analysis only)
    abandon_step: str
    screen_step: str      # step actually shown in screenshot
    img_cue: bool
    img_decoy: str
    txt_cue: bool
    txt_decoy: str
    label_flipped: bool
    theme: str
    dark: bool
    text: str = ""
    image_path: str = ""
    events: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Clickstream generation
# ---------------------------------------------------------------------------
# Different SDK versions log the same thing under different names -> lexical noise.
ALIASES = {
    "screen_view": ["screen_view", "ScreenView", "view_screen"],
    "tap_continue": ["tap_continue", "btn_next_click", "cta_continue"],
    "app_exit": ["app_exit", "session_end", "app_close", "journey_abandon"],
    "otp_fail": ["otp_verify_failed", "otp_invalid", "OTP_ERR_401"],
    "otp_resend": ["otp_resend_tap", "resend_code", "otp_resend"],
    "upload_err": ["upload_error", "doc_upload_failed", "file_rejected"],
    "field_err": ["field_error", "validation_failed", "form_err"],
    "page_load": ["page_load", "screen_render", "perf_load"],
}


def alias(rng, key):
    return rng.choice(ALIASES[key])


def normal_step_events(rng, step):
    ev = [f"{alias(rng, 'screen_view')} step={step}",
          f"{alias(rng, 'page_load')} step={step} ms={rng.randint(250, 1600)}"]
    if step == "eligibility":
        ev += [f"amount_slider_set omr={rng.choice([1500, 3000, 5000, 8000, 12000])}",
               f"tenure_select months={rng.choice([12, 24, 36, 48, 60])}"]
    elif step in ("personal_details", "employment_income"):
        for f in rng.sample(["name", "dob", "email", "mobile", "employer", "salary"], 3):
            ev.append(f"field_focus field={f}")
    elif step == "otp_verify":
        ev += ["otp_sent channel=sms", "otp_input len=6"]
    elif step == "document_upload":
        ev += [f"upload_tile_tap doc={rng.choice(['salary_certificate', 'bank_statement', 'id_copy'])}",
               "upload_success"]
    elif step == "consent_permissions":
        ev += ["consent_view", "consent_accept"]
    elif step == "offer":
        ev += ["offer_view"]
    elif step == "review_summary":
        ev += ["review_view"]
    ev.append(alias(rng, "tap_continue"))
    return ev


def cue_events(rng, reason, step):
    """Events that carry the reason signal at the abandon step."""
    if reason == "otp_failure":
        n = rng.randint(2, 4)
        ev = ["otp_sent channel=sms"]
        for _ in range(n):
            ev += ["otp_input len=6", alias(rng, "otp_fail")]
        ev += [alias(rng, "otp_resend"), "otp_resend_blocked cooldown_s=60"]
        return ev
    if reason == "doc_upload_confusion":
        ftype = rng.choice(["heic", "png", "docx", "pdf"])
        code = "FILE_TOO_LARGE" if ftype == "pdf" else "UNSUPPORTED_FORMAT"
        ev = [f"upload_tile_tap doc={rng.choice(['salary_certificate', 'bank_statement'])}",
              f"file_pick type={ftype} size_mb={rng.uniform(2.5, 9):.1f}",
              f"{alias(rng, 'upload_err')} code={code}"]
        if rng.random() < 0.7:
            ev.append("help_article_open topic=documents")
        ev.append("upload_retry")
        ev.append(f"{alias(rng, 'upload_err')} code={code}")
        return ev
    if reason == "fee_shown_late":
        return ["review_view", "fee_breakdown_expand", "scroll depth=80",
                "back_tap", f"{alias(rng, 'screen_view')} step=offer", "back_tap"]
    if reason == "rate_too_high":
        ev = ["offer_view"]
        for _ in range(rng.randint(3, 6)):
            ev.append(f"emi_slider_change months={rng.choice([24, 36, 48, 60])}")
        if rng.random() < 0.6:
            ev.append("compare_rates_tap")
        ev.append("back_tap")
        return ev
    if reason == "form_validation_error":
        fields = rng.sample(["email", "dob", "national_id", "mobile", "salary"], rng.randint(2, 3))
        ev = ["submit_tap"]
        for f in fields:
            ev.append(f"{alias(rng, 'field_err')} field={f} rule={rng.choice(['format', 'required', 'length'])}")
        ev += ["submit_tap", f"{alias(rng, 'field_err')} field={fields[0]} rule=format"]
        return ev
    if reason == "slow_page":
        ev = [f"{alias(rng, 'page_load')} step={step} ms={rng.randint(7000, 22000)}", "spinner_shown"]
        if rng.random() < 0.6:
            ev.append("retry_tap")
            ev.append(f"{alias(rng, 'page_load')} step={step} ms={rng.randint(6000, 15000)}")
        ev.append(f"network type={rng.choice(['3g', 'wifi_weak', '4g'])}")
        return ev
    if reason == "ineligible_rejection":
        status = rng.choice(["declined", "partial"])
        ev = [f"eligibility_result status={status} max_omr={rng.choice([0, 500, 1000, 1500]) if status == 'partial' else 0}"]
        if rng.random() < 0.6:
            ev.append("view_reasons_tap")
        return ev
    if reason == "session_timeout":
        return ["app_background", "__IDLE__", "session_timeout reason=inactivity"]
    if reason == "privacy_consent_concern":
        ptype = rng.choice(["sms", "contacts", "bank_statements"])
        ev = ["consent_view", "terms_open", f"terms_scroll depth={rng.choice([70, 90, 100])}",
              f"permission_prompt type={ptype}", f"permission_denied type={ptype}"]
        return ev
    raise ValueError(reason)


# Single cue-like events from other classes (decoys). One-off and realistic in
# a normal session, unlike the repeated pattern of a real cue.
DECOY_EVENTS = {
    "otp_failure": lambda r: alias(r, "otp_resend"),
    "doc_upload_confusion": lambda r: "help_article_open topic=documents",
    "fee_shown_late": lambda r: "fee_breakdown_expand",
    "form_validation_error": lambda r: f"{alias(r, 'field_err')} field=email rule=format",
    "slow_page": lambda r: f"{alias(r, 'page_load')} step=offer ms={r.randint(3500, 6000)}",
    "rate_too_high": lambda r: "emi_slider_change months=48",
    "ineligible_rejection": lambda r: "view_reasons_tap",
    "session_timeout": lambda r: "app_background",
    "privacy_consent_concern": lambda r: "terms_open",
}

GENERIC_NOISE = ["scroll depth=40", "tap_help", "lang_toggle to=ar", "lang_toggle to=en",
                 "push_received type=promo", "app_background", "app_foreground",
                 "tooltip_open", "keyboard_open", "keyboard_close", "rate_app_prompt_dismiss"]


def build_clickstream(rng, s: Session, reason: str):
    abandon_idx = STEPS.index(s.abandon_step)
    events = ["app_open"]
    for step in STEPS[:abandon_idx]:
        for e in normal_step_events(rng, step):
            if rng.random() < NOISE["txt_event_drop"]:
                continue
            events.append(e)
        if rng.random() < 0.25:
            events.append(rng.choice(GENERIC_NOISE))
    # arrive at abandon step
    events.append(f"{alias(rng, 'screen_view')} step={s.abandon_step}")
    events.append(f"{alias(rng, 'page_load')} step={s.abandon_step} ms={rng.randint(250, 1600)}")
    if s.txt_cue:
        events += cue_events(rng, reason, s.abandon_step)
    else:
        # tracking lost: keep a couple of generic events; timeouts may keep their idle gap
        events += rng.sample(GENERIC_NOISE, 2)
        if reason == "session_timeout" and rng.random() < 0.4:
            events.append("__IDLE__")
    if s.txt_decoy:
        events.insert(rng.randint(len(events) // 2, len(events)), DECOY_EVENTS[s.txt_decoy](rng))
    events.append(alias(rng, "app_exit"))

    # timestamps
    t = 0.0
    out = []
    for e in events:
        if e == "__IDLE__":
            t += rng.uniform(420, 1800)
            continue
        out.append(f"t+{t:.1f}s {e}")
        t += rng.expovariate(1 / 6.0) + 0.5
    device = rng.choice(["ios_17", "ios_18", "android_13", "android_14"])
    lang = rng.choice(["en", "en", "ar"])
    header = f"device={device} lang={lang} channel={rng.choice(['app', 'app', 'web_mobile'])}"
    return out, header + " | " + " | ".join(out)


# ---------------------------------------------------------------------------
# Screen rendering (HTML -> PNG)
# ---------------------------------------------------------------------------
THEMES = {
    "teal": ("#0f766e", "#ccfbf1"),
    "indigo": ("#4338ca", "#e0e7ff"),
    "crimson": ("#9f1239", "#ffe4e6"),
    "amber": ("#b45309", "#fef3c7"),
    "slate": ("#334155", "#e2e8f0"),
}
FONTS = ["Arial, sans-serif", "Helvetica, sans-serif", "'DejaVu Sans', sans-serif",
         "Verdana, sans-serif", "Georgia, serif"]

STEP_TITLES = {
    "welcome": "Personal loan in minutes",
    "eligibility": "How much do you need?",
    "personal_details": "Tell us about you",
    "otp_verify": "Verify your mobile",
    "employment_income": "Work and income",
    "document_upload": "Upload documents",
    "consent_permissions": "Your data, your choice",
    "offer": "Your loan offer",
    "review_summary": "Review and confirm",
}


def field_html(label, value, error=None):
    border = "#dc2626" if error else "var(--line)"
    err = f'<div class="err">{error}</div>' if error else ""
    return (f'<div class="field"><label>{label}</label>'
            f'<div class="input" style="border-color:{border}">{value}</div>{err}</div>')


def body_html(rng, step, cue_reason):
    """Return body HTML for `step`; if cue_reason is set, render that reason's visual cue."""
    amt = rng.choice([1500, 3000, 5000, 8000, 12000])
    months = rng.choice([12, 24, 36, 48, 60])
    if step == "welcome":
        return (f'<div class="hero"><div class="big">OMR {amt:,}</div>'
                f'<p>Apply in under 10 minutes. No branch visit.</p></div>'
                + "".join(f'<div class="row">✓ {x}</div>' for x in
                          ["Instant decision", "Flexible tenure", "Transparent pricing"]))
    if step == "eligibility":
        chips = "".join(f'<span class="chip{" on" if m == months else ""}">{m} m</span>'
                        for m in [12, 24, 36, 48, 60])
        return (f'<div class="card"><label>Loan amount</label><div class="big">OMR {amt:,}</div>'
                f'<div class="slider"><div style="width:{rng.randint(20, 90)}%"></div></div></div>'
                f'<div class="card"><label>Tenure</label><div>{chips}</div></div>')
    if step in ("personal_details", "employment_income"):
        if step == "personal_details":
            fields = [("Full name", "A. Example"), ("Date of birth", "14/03/1990"),
                      ("National ID", "•••• 4821"), ("Email", "user@example.com"),
                      ("Mobile", "+968 9••• ••12")]
        else:
            fields = [("Employer", "Example Trading LLC"), ("Employment type", "Salaried ▾"),
                      ("Monthly salary (OMR)", f"{rng.randint(4, 30) * 100}"),
                      ("Years at employer", str(rng.randint(1, 15)))]
        errs = {}
        if cue_reason == "form_validation_error":
            msgs = ["Enter a valid value", "This field is required", "Use format DD/MM/YYYY",
                    "Must be 8 digits", "Enter a valid email address"]
            for i in rng.sample(range(len(fields)), rng.randint(2, 3)):
                errs[i] = rng.choice(msgs)
        html = "".join(field_html(l, v, errs.get(i)) for i, (l, v) in enumerate(fields))
        if errs:
            html = '<div class="banner-err">Please fix the highlighted fields</div>' + html
        return html
    if step == "otp_verify":
        bad = cue_reason == "otp_failure"
        col = "#dc2626" if bad else "var(--line)"
        boxes = "".join(f'<span class="otp" style="border-color:{col}">{rng.randint(0, 9) if bad or rng.random() < .5 else ""}</span>'
                        for _ in range(6))
        html = f'<p>Enter the 6-digit code sent to +968 9••• ••12</p><div class="otprow">{boxes}</div>'
        if bad:
            html += (f'<div class="err big-err">Incorrect code. {rng.choice(["1 attempt", "2 attempts"])} left</div>'
                     f'<p class="muted">Resend code in 0:{rng.randint(20, 59)}</p>')
        else:
            html += '<p class="link">Resend code</p>'
        return html
    if step == "document_upload":
        docs = ["Salary certificate (stamped)", "Bank statement – last 3 months", "ID copy – front and back"]
        tiles = ""
        bad_i = rng.randrange(2) if cue_reason == "doc_upload_confusion" else -1
        for i, d in enumerate(docs):
            if i == bad_i:
                tiles += (f'<div class="tile bad"><b>{d}</b><div class="err">Upload failed: '
                          f'{rng.choice(["format not supported (HEIC)", "file larger than 2 MB", "document not legible"])}'
                          f'</div><div class="muted">Accepted: PDF, JPG · max 2 MB · attested if issued abroad*</div></div>')
            else:
                done = rng.random() < 0.5
                tiles += f'<div class="tile"><b>{d}</b><div class="muted">{"✓ Uploaded" if done else "Tap to upload"}</div></div>'
        if bad_i >= 0:
            tiles += '<p class="muted small">*See section 4.2(b) of the document checklist for exceptions.</p>'
        return tiles
    if step == "consent_permissions":
        html = ('<div class="card"><p>To assess your application we use data from credit bureaus and, '
                'with your permission, your device.</p>'
                '<div class="row">☐ Share bureau report</div><div class="row">☐ Marketing messages</div></div>')
        if cue_reason == "privacy_consent_concern":
            what = rng.choice(["SMS messages", "contacts", "bank statements via open banking", "SMS messages and contacts"])
            html += (f'<div class="modal-bg"><div class="modal"><b>Allow FauxLoan to access your {what}?</b>'
                     f'<p class="muted">Required to continue. Data retained for 7 years.</p>'
                     f'<div class="mbtn"><span>Don\'t allow</span><span class="pri">Allow</span></div></div></div>')
        return html
    if step == "offer":
        if cue_reason == "ineligible_rejection":
            if rng.random() < 0.5:
                return ('<div class="card center"><div class="big">😔</div><b>We can\'t approve your application right now</b>'
                        '<p class="muted">Based on the information provided you do not meet our current criteria.</p>'
                        '<p class="link">Why was I declined?</p></div>')
            return (f'<div class="card center"><b>We can offer a lower amount</b>'
                    f'<div class="big">OMR {rng.choice([500, 1000, 1500]):,}</div>'
                    f'<p class="muted">You requested OMR {amt:,}</p></div>')
        apr = rng.uniform(13.5, 18.5) if cue_reason == "rate_too_high" else rng.uniform(5.2, 7.9)
        emi = amt * (1 + apr / 100 * months / 12) / months
        hi = ' style="color:#dc2626"' if cue_reason == "rate_too_high" else ""
        html = (f'<div class="card center"><label>Approved amount</label><div class="big">OMR {amt:,}</div></div>'
                f'<div class="grid"><div class="card"><label>Interest rate (APR)</label><div class="mid"{hi}>{apr:.2f}%</div></div>'
                f'<div class="card"><label>Monthly</label><div class="mid">OMR {emi:,.0f}</div></div></div>'
                f'<div class="card"><label>Tenure</label><div class="slider"><div style="width:{months / 60 * 100:.0f}%"></div></div>{months} months</div>')
        if cue_reason == "rate_too_high":
            html += '<p class="muted small">Rate based on your risk profile. Compare with other offers ›</p>'
        return html
    if step == "review_summary":
        apr = rng.uniform(5.2, 7.9)
        rows = [("Amount", f"OMR {amt:,}"), ("Tenure", f"{months} months"),
                ("APR", f"{apr:.2f}%"), ("Monthly instalment", f"OMR {amt * (1 + apr / 100 * months / 12) / months:,.0f}")]
        html = '<div class="card">' + "".join(f'<div class="kv"><span>{k}</span><b>{v}</b></div>' for k, v in rows)
        if cue_reason == "fee_shown_late":
            fee = round(amt * rng.uniform(0.01, 0.025))
            ins = rng.choice([45, 60, 85, 120])
            html += (f'<div class="kv fee"><span>Processing fee</span><b>OMR {fee:,} + VAT</b></div>'
                     f'<div class="kv fee"><span>Mandatory life cover</span><b>OMR {ins}</b></div>'
                     f'<div class="kv"><span>Total payable</span><b>OMR {amt + fee + ins:,} ↑</b></div>')
        html += '</div><div class="row small">☐ I agree to the terms and conditions</div>'
        return html
    raise ValueError(step)


OVERLAYS = {
    "slow_page": lambda rng: (
        '<div class="overlay"><div class="spinner"></div><p>'
        + rng.choice(["Still loading…", "This is taking longer than usual", "Please wait…"]) + '</p></div>'
        if rng.random() < 0.6 else '__SKELETON__'),
    "session_timeout": lambda rng: (
        '<div class="modal-bg"><div class="modal"><b>Session expired</b><p class="muted">'
        'For your security you were logged out after inactivity.</p><div class="mbtn"><span class="pri">Log in again</span></div></div></div>'),
}

CSS = """
*{box-sizing:border-box} html{background:var(--bg)} body{margin:0;font-family:var(--font);background:var(--bg);color:var(--fg);width:512px;min-height:900px;font-size:calc(15px*var(--scale))}
.top{background:var(--pri);color:#fff;padding:14px 18px;display:flex;justify-content:space-between;align-items:center}
.brand{font-weight:700;letter-spacing:.5px}.prog{height:5px;background:var(--soft)}.prog div{height:5px;background:var(--pri)}
.wrap{padding:18px;position:relative;min-height:760px} h1{font-size:1.4em;margin:6px 0 4px} .stepn{color:var(--muted);font-size:.85em}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;margin:12px 0}
.big{font-size:2.1em;font-weight:700}.mid{font-size:1.5em;font-weight:700}.center{text-align:center}
label{display:block;color:var(--muted);font-size:.85em;margin-bottom:4px}
.field{margin:12px 0}.input{border:1.5px solid var(--line);border-radius:8px;padding:11px;background:var(--card)}
.err{color:#dc2626;font-size:.85em;margin-top:4px}.big-err{font-size:1em;font-weight:700;margin:12px 0}
.banner-err{background:#fee2e2;color:#991b1b;padding:10px;border-radius:8px;margin:8px 0}
.muted{color:var(--muted)}.small{font-size:.8em}.link{color:var(--pri);font-weight:600}
.chip{display:inline-block;padding:6px 10px;border:1px solid var(--line);border-radius:16px;margin:3px}.chip.on{background:var(--pri);color:#fff}
.slider{height:8px;background:var(--soft);border-radius:4px;margin:12px 0}.slider div{height:8px;background:var(--pri);border-radius:4px}
.otprow{display:flex;gap:8px;margin:16px 0}.otp{width:52px;height:60px;border:2px solid;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:1.5em}
.tile{border:1.5px dashed var(--line);border-radius:10px;padding:14px;margin:10px 0}.tile.bad{border-color:#dc2626;background:#fef2f2;color:#111}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}.kv{display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid var(--line)}
.kv.fee{background:#fef9c3;color:#111;padding:8px 6px}.row{padding:8px 0}
.hero{background:var(--soft);border-radius:14px;padding:22px;margin:10px 0;color:#111}
.btn{position:absolute;bottom:18px;left:18px;right:18px;background:var(--pri);color:#fff;text-align:center;padding:15px;border-radius:12px;font-weight:700}
.modal-bg{position:fixed;inset:0;background:rgba(0,0,0,.45);display:flex;align-items:center;justify-content:center;padding:30px}
.modal{background:#fff;color:#111;border-radius:14px;padding:20px;width:100%}.mbtn{display:flex;justify-content:flex-end;gap:22px;margin-top:12px;font-weight:600}.pri{color:#2563eb}
.overlay{position:fixed;inset:0;background:rgba(255,255,255,.85);display:flex;flex-direction:column;align-items:center;justify-content:center;color:#333}
.spinner{width:56px;height:56px;border:6px solid #ddd;border-top-color:var(--pri);border-radius:50%}
.sk{background:linear-gradient(90deg,#e5e7eb,#f3f4f6);border-radius:8px;margin:12px 0}
.promo{background:#16a34a;color:#fff;padding:10px 14px;font-size:.85em}.chat{position:absolute;right:16px;bottom:90px;width:54px;height:54px;border-radius:50%;background:var(--pri);color:#fff;display:flex;align-items:center;justify-content:center;font-size:1.4em}
.toast{position:absolute;left:30px;right:30px;top:12px;background:#dc2626;color:#fff;padding:8px 12px;border-radius:8px;font-size:.85em}
"""


def render_html(rng, s: Session, reason: str):
    pri, soft = THEMES[s.theme]
    if s.dark:
        bg, fg, card, line, muted = "#0b1220", "#e5e7eb", "#111827", "#374151", "#9ca3af"
    else:
        bg, fg, card, line, muted = "#f8fafc", "#0f172a", "#ffffff", "#cbd5e1", "#64748b"
    font = rng.choice(FONTS)
    scale = rng.choice([0.92, 1.0, 1.0, 1.08])
    step = s.screen_step

    # Which visual cue to draw on this screen
    cue_reason = reason if (s.img_cue and step == s.abandon_step) else None
    overlay = ""
    body = None
    if cue_reason in OVERLAYS:
        ov = OVERLAYS[cue_reason](rng)
        if ov == "__SKELETON__":
            body = "".join(f'<div class="sk" style="height:{rng.randint(40, 120)}px"></div>' for _ in range(rng.randint(4, 6)))
        else:
            overlay = ov
        cue_for_body = None
    else:
        cue_for_body = cue_reason
    if body is None:
        body = body_html(rng, step, cue_for_body)

    # Visual decoy from another class
    if s.img_decoy == "form_validation_error":
        overlay += f'<div class="toast">{rng.choice(["Something went wrong. Try again.", "Check your connection"])}</div>'
    elif s.img_decoy == "slow_page":
        body += '<div class="sk" style="height:60px"></div><div class="sk" style="height:60px"></div>'
    elif s.img_decoy == "fee_shown_late":
        body += '<div class="kv fee"><span>Fees</span><b>See schedule of charges</b></div>'
    elif s.img_decoy == "privacy_consent_concern":
        body += '<p class="muted small">We value your privacy. Manage permissions in Settings.</p>'
    elif s.img_decoy == "rate_too_high":
        body += f'<p class="muted small">Rates from {rng.uniform(5, 8):.2f}% APR</p>'

    promo = ('<div class="promo">' + rng.choice(["🎉 0% fees on credit cards this month", "Refer a friend, get OMR 10",
                                                  "New: pay bills with one tap"]) + '</div>') if rng.random() < 0.25 else ""
    chat = '<div class="chat">💬</div>' if rng.random() < 0.3 else ""
    idx = STEPS.index(step)
    btn = rng.choice(["Continue", "Next", "Confirm", "Submit"]) if step != "welcome" else "Get started"
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
:root{{--pri:{pri};--soft:{soft};--bg:{bg};--fg:{fg};--card:{card};--line:{line};--muted:{muted};--font:{font};--scale:{scale}}}
{CSS}</style></head><body>
<div class="top"><span class="brand">FauxLoan</span><span>{rng.choice(['☰', '✕', 'EN | ع'])}</span></div>
<div class="prog"><div style="width:{(idx + 1) / len(STEPS) * 100:.0f}%"></div></div>{promo}
<div class="wrap"><div class="stepn">Step {idx + 1} of {len(STEPS)}</div><h1>{STEP_TITLES[step]}</h1>
{body}{chat}<div class="btn">{btn}</div>{overlay}</div></body></html>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def make_session(rng, i):
    reason = REASONS[i % len(REASONS)]          # balanced classes
    abandon = rng.choice(ABANDON_STEPS[reason])
    prev_step = rng.random() < NOISE["img_prev_step"] and STEPS.index(abandon) > 0
    screen_step = STEPS[STEPS.index(abandon) - 1] if prev_step else abandon
    img_cue = (not prev_step) and rng.random() >= NOISE["img_cue_hidden"]
    others = [r for r in REASONS if r != reason]
    img_decoy = rng.choice(["form_validation_error", "slow_page", "fee_shown_late",
                            "privacy_consent_concern", "rate_too_high"]) if rng.random() < NOISE["img_decoy"] else ""
    if img_decoy == reason:
        img_decoy = ""
    txt_cue = rng.random() >= NOISE["txt_cue_dropped"]
    txt_decoy = rng.choice(others) if rng.random() < NOISE["txt_decoy"] else ""
    flipped = rng.random() < NOISE["label_flip"]
    label = rng.choice(others) if flipped else reason
    return Session(
        session_id=f"s{i:05d}", label=label, true_reason=reason, abandon_step=abandon,
        screen_step=screen_step, img_cue=img_cue, img_decoy=img_decoy, txt_cue=txt_cue,
        txt_decoy=txt_decoy, label_flipped=flipped, theme=rng.choice(list(THEMES)),
        dark=rng.random() < 0.15), reason


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=900)
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright

    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "screens").mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": args.width, "height": args.height})
        for i in range(args.n):
            s, reason = make_session(rng, i)
            s.events, s.text = build_clickstream(rng, s, reason)
            page.set_content(render_html(rng, s, reason), wait_until="load")
            s.image_path = f"screens/{s.session_id}.png"
            page.screenshot(path=str(out / s.image_path), clip={"x": 0, "y": 0, "width": args.width, "height": args.height})
            rows.append(s)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{args.n} sessions  ({time.time() - t0:.0f}s)")
        browser.close()

    rng.shuffle(rows)
    with open(out / "sessions.jsonl", "w") as f:
        for s in rows:
            f.write(json.dumps(asdict(s)) + "\n")
    cols = [k for k in asdict(rows[0]) if k != "events"]
    with open(out / "sessions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in rows:
            d = asdict(s)
            d.pop("events")
            w.writerow(d)
    meta = {"n": len(rows), "seed": args.seed, "reasons": REASONS, "noise": NOISE,
            "note": "SYNTHETIC BENCHMARK - all data generated by generate_data.py"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {len(rows)} sessions to {out}/ in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
