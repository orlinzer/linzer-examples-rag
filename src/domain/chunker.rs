use crate::domain::{ChunkId, DocumentChunk, DocumentId};

/// Structure-aware text chunker that preserves Markdown/paragraph boundaries before
/// applying sliding-window splitting with configurable character overlap.
#[derive(Debug, Clone, Copy)]
pub struct TextChunker {
    pub chunk_size: usize,
    pub chunk_overlap: usize,
}

impl TextChunker {
    #[must_use]
    pub const fn new(chunk_size: usize, chunk_overlap: usize) -> Self {
        Self {
            chunk_size,
            chunk_overlap,
        }
    }

    #[must_use]
    pub fn chunk_document(
        &self,
        document_id: &DocumentId,
        namespace: &str,
        text: &str,
        page_count: Option<u32>,
    ) -> Vec<DocumentChunk> {
        let normalized = text.replace("\r\n", "\n");
        let paragraphs: Vec<&str> = normalized
            .split("\n\n")
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .collect();

        if paragraphs.is_empty() {
            return Vec::new();
        }

        let mut raw_chunks: Vec<String> = Vec::new();
        let mut current = String::new();

        for para in paragraphs {
            if para.chars().count() > self.chunk_size {
                if !current.is_empty() {
                    raw_chunks.push(std::mem::take(&mut current));
                }
                raw_chunks.extend(self.split_long_segment(para));
                continue;
            }

            let separator_len = if current.is_empty() { 0 } else { 2 };
            if current.chars().count() + separator_len + para.chars().count() > self.chunk_size
                && !current.is_empty()
            {
                let finished = std::mem::take(&mut current);
                let tail = overlap_tail(&finished, self.chunk_overlap);
                raw_chunks.push(finished);
                if !tail.is_empty()
                    && tail.chars().count() + 2 + para.chars().count() <= self.chunk_size
                {
                    current.push_str(&tail);
                    current.push_str("\n\n");
                }
            }

            if !current.is_empty() {
                current.push_str("\n\n");
            }
            current.push_str(para);
        }

        if !current.is_empty() {
            raw_chunks.push(current);
        }

        raw_chunks
            .into_iter()
            .enumerate()
            .map(|(idx, content)| DocumentChunk {
                id: ChunkId(format!("{}-chunk-{idx}", document_id.0)),
                document_id: document_id.clone(),
                chunk_index: idx,
                page_number: page_count.map(|_| 1),
                namespace: namespace.to_string(),
                content,
            })
            .collect()
    }

    fn split_long_segment(&self, segment: &str) -> Vec<String> {
        let words: Vec<&str> = segment.split_whitespace().collect();
        let mut parts = Vec::new();
        let mut current = String::new();

        for word in words {
            let sep = usize::from(!current.is_empty());
            if current.chars().count() + sep + word.chars().count() > self.chunk_size
                && !current.is_empty()
            {
                let finished = std::mem::take(&mut current);
                let tail = overlap_tail(&finished, self.chunk_overlap);
                parts.push(finished);
                if !tail.is_empty()
                    && tail.chars().count() + 1 + word.chars().count() <= self.chunk_size
                {
                    current.push_str(&tail);
                }
            }
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(word);
        }

        if !current.is_empty() {
            parts.push(current);
        }

        parts
    }
}

fn overlap_tail(text: &str, overlap_chars: usize) -> String {
    if overlap_chars == 0 {
        return String::new();
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= overlap_chars {
        return text.to_string();
    }
    let slice: String = chars[chars.len() - overlap_chars..].iter().collect();
    slice.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_markdown_sections_with_overlap() {
        let chunker = TextChunker::new(60, 15);
        let text = "# Privacy Policy\n\nData stays on premises.\n\nNo external cloud LLM APIs are ever called.\n\nAudit logs record every retrieval.";
        let chunks =
            chunker.chunk_document(&DocumentId("doc-1".to_string()), "legal", text, Some(1));

        assert!(chunks.len() >= 2);
        assert_eq!(chunks[0].chunk_index, 0);
        assert_eq!(chunks[0].namespace, "legal");
        assert!(chunks.iter().any(|c| c.content.contains("Audit logs")));
    }
}
