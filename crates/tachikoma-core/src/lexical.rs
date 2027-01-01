//! Shared lexical analysis for stored passages, live notes and queries.
use jieba_rs::Jieba;
use std::{collections::HashSet, sync::LazyLock};

static JIEBA: LazyLock<Jieba> = LazyLock::new(Jieba::new);
static STOP_WORDS: LazyLock<HashSet<&str>> =
    LazyLock::new(|| stop_words::get("zh").iter().copied().collect());

fn is_cjk(c: char) -> bool {
    matches!(c, '\u{3400}'..='\u{9fff}' | '\u{f900}'..='\u{faff}'
        | '\u{20000}'..='\u{323af}' | '\u{3040}'..='\u{30ff}' | '\u{ac00}'..='\u{d7af}')
}

/// The chunk splitter can still cut between CJK characters. Changing the
/// lexical analyzer must not move existing passage or overlap boundaries.
pub fn continues_word(c: char) -> bool {
    c.is_alphanumeric() && !is_cjk(c)
}

/// Keep non-ASCII alphabetic runs such as Greek words intact. Jieba would
/// emit their letters separately, losing context-sensitive lowercasing.
pub fn words(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut pending = 0;
    let mut start = 0;
    for (end, c) in text.char_indices().chain([(text.len(), ' ')]) {
        if continues_word(c) {
            continue;
        }
        let run = &text[start..end];
        if !run.is_ascii() {
            segment(&text[pending..start], &mut terms);
            push_term(run, &mut terms);
            pending = end;
        }
        start = end + c.len_utf8();
    }
    segment(&text[pending..], &mut terms);
    terms
}

fn segment(text: &str, terms: &mut Vec<String>) {
    if text.is_empty() {
        return;
    }
    for token in JIEBA.cut_for_search(text, true) {
        if token.word.chars().any(char::is_alphanumeric) {
            push_term(token.word, terms);
        }
    }
}

fn push_term(term: &str, terms: &mut Vec<String>) {
    let lower = term.to_lowercase();
    if STOP_WORDS.contains(lower.as_str()) {
        return;
    }
    // Each byte becomes two hex digits in a PostgreSQL lexeme (2 KiB limit).
    if lower.len() <= 1000 {
        terms.push(lower);
    } else {
        let mut rest = lower.as_str();
        while !rest.is_empty() {
            let (term, tail) = rest.split_at(rest.floor_char_boundary(1000));
            terms.push(term.to_owned());
            rest = tail;
        }
    }
}

/// Index headings and bodies as distinct runs, retaining term frequencies.
pub fn passage_tokens(heading: &str, content: &str) -> Vec<String> {
    let mut tokens = words(heading);
    tokens.extend(words(content));
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_terms_include_dictionary_subwords_and_keep_frequencies() {
        assert_eq!(
            words("南京市长江大桥"),
            ["南京", "京市", "南京市", "长江", "大桥", "长江大桥"]
        );
        assert_eq!(
            words("Logseq 的向量召回为什么下降？"),
            ["logseq", "向量", "召回", "下降"]
        );
        assert!(words("我 的 了 ？").is_empty());
        assert_eq!(
            passage_tokens("BM25 的", "BM25 BM25"),
            ["bm25", "bm25", "bm25"]
        );
    }

    #[test]
    fn mixed_scripts_keep_whole_words_and_fit_postgres_lexemes() {
        assert_eq!(words("foo_bar-v2.1"), ["foo", "bar", "v2", "foo_bar-v2.1"]);
        assert_eq!(
            words("中文ΟΣ的Résumé，BM25"),
            ["中文", "ος", "résumé", "bm25"]
        );
        let run = format!("{}ΟΣ", "a".repeat(999));
        assert_eq!(words(&run), ["a".repeat(999), "ος".into()]);
        assert_eq!(words(&"x".repeat(1001)), ["x".repeat(1000), "x".into()]);
    }
}
