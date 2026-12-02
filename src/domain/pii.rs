use std::sync::LazyLock;

use regex::Regex;

static EMAIL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b").expect("valid email regex")
});

static IBAN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b[A-Z]{2}[0-9]{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,3})?\b")
        .expect("valid iban regex")
});

static PHONE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?:\+[0-9]{1,3}[\s.-]?)?(?:\([0-9]{2,4}\)|[0-9]{2,4})[\s.-][0-9]{3,4}[\s.-][0-9]{3,4}\b",
    )
    .expect("valid phone regex")
});

/// Output of regex-based PII redaction prior to indexing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedactionResult {
    pub redacted_text: String,
    pub total_redactions: usize,
}

/// Redacts common GDPR PII patterns (emails, IBANs, phone numbers) deterministically.
#[must_use]
pub fn redact_pii(input: &str) -> RedactionResult {
    let mut total = 0usize;

    let step1 = EMAIL_RE.replace_all(input, |_: &regex::Captures<'_>| {
        total += 1;
        "[REDACTED_EMAIL]"
    });
    let step2 = IBAN_RE.replace_all(&step1, |_: &regex::Captures<'_>| {
        total += 1;
        "[REDACTED_IBAN]"
    });
    let step3 = PHONE_RE.replace_all(&step2, |_: &regex::Captures<'_>| {
        total += 1;
        "[REDACTED_PHONE]"
    });

    RedactionResult {
        redacted_text: step3.into_owned(),
        total_redactions: total,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_emails_ibans_and_phone_numbers() {
        let text =
            "Contact alice@example.com or +49 30 1234 5678 for IBAN DE89 3704 0044 0532 0130 00.";
        let res = redact_pii(text);
        assert_eq!(res.total_redactions, 3);
        assert!(res.redacted_text.contains("[REDACTED_EMAIL]"));
        assert!(res.redacted_text.contains("[REDACTED_PHONE]"));
        assert!(res.redacted_text.contains("[REDACTED_IBAN]"));
        assert!(!res.redacted_text.contains("alice@example.com"));
    }
}
