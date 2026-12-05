import streamlit as st


APP_STYLES = """
<style>
.st-key-app-brand {
    padding: 0.35rem 0 0.8rem;
    border-bottom: 1px solid #28303d;
    margin-bottom: 0.8rem;
}

.st-key-app-hero {
    padding: clamp(1.35rem, 3vw, 2.2rem);
    border: 1px solid #2a3040;
    border-radius: 1.15rem;
    background:
        radial-gradient(ellipse at 92% 8%, rgba(109, 92, 231, 0.17), transparent 38%),
        linear-gradient(135deg, #151a25 0%, #10141d 72%);
    margin-bottom: 1.25rem;
}

.st-key-app-hero h1 {
    letter-spacing: -0.035em;
    font-size: clamp(2rem, 4vw, 2.8rem);
    line-height: 1.12;
    margin-bottom: 0.4rem;
}

.st-key-app-hero p {
    color: #aab3c2;
    font-size: 1rem;
    max-width: 48rem;
}

.st-key-upload-card,
.st-key-document-overview,
.st-key-translation-panel,
.st-key-chat-empty-state,
.st-key-empty-state {
    border: 1px solid #28303d;
    border-radius: 1rem;
    background: #111620;
    padding: 0.9rem 1rem;
}

.st-key-empty-state {
    padding: clamp(1.4rem, 4vw, 2.4rem);
    text-align: center;
    background:
        radial-gradient(ellipse at 50% 0%, rgba(109, 92, 231, 0.12), transparent 58%),
        #111620;
}

.st-key-empty-state p {
    max-width: 40rem;
    margin-inline: auto;
}

.st-key-document-overview {
    margin-bottom: 1.2rem;
}

div[class*="st-key-message-user-"] {
    border: 1px solid #30364a;
    border-radius: 1rem;
    background: #171b28;
    padding: 0.2rem 0.8rem;
    margin: 0.45rem 0;
}

div[class*="st-key-message-assistant-"] {
    border: 1px solid #252d3b;
    border-left: 2px solid #7869ec;
    border-radius: 1rem;
    background: #111620;
    padding: 0.2rem 0.8rem;
    margin: 0.45rem 0;
}

.st-key-chat-empty-state {
    border-style: dashed;
    text-align: center;
    margin: 1rem 0;
}

@media (max-width: 700px) {
    .st-key-app-hero {
        padding: 1.15rem;
        border-radius: 0.9rem;
    }

    .st-key-app-hero h1 {
        font-size: clamp(1.7rem, 8vw, 2.2rem);
    }

    .st-key-upload-card,
    .st-key-document-overview,
    .st-key-chat-empty-state,
    .st-key-empty-state {
        padding: 0.75rem;
    }

    div[class*="st-key-message-user-"],
    div[class*="st-key-message-assistant-"] {
        padding: 0.15rem 0.55rem;
    }
}
</style>
"""


def apply_app_styles() -> None:
    st.html(APP_STYLES)
