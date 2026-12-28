//! Client-side experiment for coordinated English requests. No labels enter retrieval.
use serde_json::Value;
use std::collections::HashSet;

/// Recognize a pair of search targets or a repeated question word.
/// Leave quotations and ambiguous conjunctions in ordinary questions intact.
pub(super) fn split(question: &str) -> Option<(&str, &str)> {
    if question.contains(['"', '“', '”']) {
        return None;
    }
    let text = question.trim().trim_end_matches(['?', '.']);
    let lower = text.to_ascii_lowercase();
    let (verb, rest) = lower.split_once(' ')?;
    let (start, separator) = match verb {
        "compare" => (verb.len() + 1, " with "),
        "find" | "locate" | "identify" => {
            let prefix = rest.strip_prefix("both ").unwrap_or(rest);
            (text.len() - prefix.len(), " and ")
        }
        _ => (0, " and "),
    };
    let (left, right) = text[start..].split_at(lower[start..].find(separator)?);
    let left = left.trim_end_matches([',', ' ']);
    let right = right[separator.len()..].trim();
    if start == 0
        && !matches!(
            right
                .split_whitespace()
                .next()?
                .to_ascii_lowercase()
                .as_str(),
            "who" | "what" | "where" | "when" | "which" | "why" | "how"
        )
    {
        return None;
    }
    (left.split_whitespace().count() >= 2 && right.split_whitespace().count() >= 2)
        .then_some((left, right))
}

/// Rerank scores from independent lists have no common scale. Alternate by rank.
pub(super) fn merge(left: &[Value], right: &[Value], limit: usize) -> Vec<Value> {
    let mut seen = HashSet::new();
    (0..left.len().max(right.len()))
        .flat_map(|rank| [left.get(rank), right.get(rank)])
        .flatten()
        .filter(|hit| seen.insert(&hit["passage_id"]))
        .take(limit)
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn separates_requests_without_splitting_a_quote_or_a_list() {
        assert_eq!(
            split("Who murders sleep, and who wonders what dreams may follow death?"),
            Some((
                "Who murders sleep",
                "who wonders what dreams may follow death"
            ))
        );
        assert_eq!(
            split("Identify both the list of vices and the battle in question."),
            Some(("the list of vices", "the battle in question"))
        );
        assert_eq!(
            split("Compare the first speaker with the last speaker."),
            Some(("the first speaker", "the last speaker"))
        );
        assert_eq!(split("Find \"day and night\" in the poem."), None);
        assert_eq!(split("Who mentions walks, meals and bed?"), None);
    }

    #[test]
    fn overlapping_lists_share_one_five_passage_budget() {
        let hit = |id| json!({"passage_id": id});
        let left = [1, 2, 3, 4, 5].map(hit);
        let right = [6, 1, 7, 8, 9].map(hit);
        assert_eq!(merge(&left, &right, 5), [1, 6, 2, 3, 7].map(hit));
    }
}
