use std::path::Path;

use crate::domain::{ParsedDocument, RagError};
use crate::ports::DocumentParser;

/// Pure-Rust parser for UTF-8 Markdown and plain-text documents.
#[derive(Debug, Default, Clone, Copy)]
pub struct PlainTextDocumentParser;

impl DocumentParser for PlainTextDocumentParser {
    fn supported_extensions(&self) -> &'static [&'static str] {
        &["txt", "md", "markdown"]
    }

    fn parse(&self, filename: &str, bytes: &[u8]) -> Result<ParsedDocument, RagError> {
        let content = std::str::from_utf8(bytes)
            .map_err(|err| RagError::ParseError(format!("invalid UTF-8 in '{filename}': {err}")))?
            .to_string();

        Ok(ParsedDocument {
            filename: filename.to_string(),
            content,
            page_count: Some(1),
        })
    }
}

/// Pure-Rust parser for digital PDF documents using `pdf-extract`.
#[derive(Debug, Default, Clone, Copy)]
pub struct PdfDocumentParser;

impl DocumentParser for PdfDocumentParser {
    fn supported_extensions(&self) -> &'static [&'static str] {
        &["pdf"]
    }

    fn parse(&self, filename: &str, bytes: &[u8]) -> Result<ParsedDocument, RagError> {
        let extracted = pdf_extract::extract_text_from_mem(bytes).map_err(|err| {
            RagError::ParseError(format!("failed to parse PDF '{filename}': {err}"))
        })?;

        Ok(ParsedDocument {
            filename: filename.to_string(),
            content: extracted.trim().to_string(),
            page_count: Some(1),
        })
    }
}

/// Composite `v1` parser routing `.txt`, `.md`, `.markdown`, and `.pdf` files to pure-Rust parsers.
#[derive(Debug, Default, Clone, Copy)]
pub struct CompositeDocumentParser {
    text: PlainTextDocumentParser,
    pdf: PdfDocumentParser,
}

impl CompositeDocumentParser {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            text: PlainTextDocumentParser,
            pdf: PdfDocumentParser,
        }
    }
}

impl DocumentParser for CompositeDocumentParser {
    fn supported_extensions(&self) -> &'static [&'static str] {
        &["txt", "md", "markdown", "pdf"]
    }

    fn parse(&self, filename: &str, bytes: &[u8]) -> Result<ParsedDocument, RagError> {
        let ext = Path::new(filename)
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();

        match ext.as_str() {
            "txt" | "md" | "markdown" => self.text.parse(filename, bytes),
            "pdf" => self.pdf.parse(filename, bytes),
            other => Err(RagError::UnsupportedDocument(format!(
                "extension '.{other}' is not supported (expected txt, md, markdown, or pdf)"
            ))),
        }
    }
}
