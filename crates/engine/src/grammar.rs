use llisp_core::CapabilitySpec;

/// A decoding grammar built from one policy's capabilities. Under it the
/// model can write an answer or a call to one of exactly these capabilities.
///
/// A sketch: output that opens with `{` must be a call, and a call must name
/// one of these capabilities. Deriving argument rules from each schema comes
/// with the edge runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grammar {
    pub gbnf: String,
}

impl Grammar {
    pub fn for_capabilities(specs: &[&CapabilitySpec]) -> Grammar {
        let names: Vec<String> = specs
            .iter()
            .map(|spec| format!("\"\\\"{}\\\"\"", spec.id.name))
            .collect();
        let gbnf = if names.is_empty() {
            "root ::= answer\nanswer ::= [^\\x00]*\n".to_string()
        } else {
            format!(
                "root ::= call | answer\n\
                 answer ::= ([^{{\\x00] [^\\x00]*)?\n\
                 call ::= \"{{\\\"capability\\\":\" name \",\\\"args\\\":\" object \"}}\"\n\
                 name ::= {}\n\
                 object ::= \"{{\" [^\\x00]* \"}}\"\n",
                names.join(" | ")
            )
        };
        Grammar { gbnf }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_answer_cannot_stand_in_for_a_call() {
        let grammar = Grammar::for_capabilities(&[]);
        assert!(!grammar.gbnf.contains("call"));

        let spec: CapabilitySpec = serde_json::from_value(serde_json::json!({
            "id": "notes.append@1",
            "summary": "",
            "args": {},
            "result": {},
            "effects": [],
        }))
        .unwrap();
        let grammar = Grammar::for_capabilities(&[&spec]);
        assert!(grammar.gbnf.contains("answer ::= ([^{\\x00] [^\\x00]*)?"));
        assert!(grammar.gbnf.contains("name ::= \"\\\"notes.append\\\"\""));
    }
}
