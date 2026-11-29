use llisp_core::CapabilitySpec;

/// A decoding grammar built from one policy's capabilities. Under it the
/// model can write an answer or a call to one of exactly these capabilities.
///
/// A call is real JSON: `{"capability":<one of the names>,"args":<object>}`.
/// An answer cannot open with `{`, nor with a space, tab or line break that
/// trimming would remove to uncover one. Argument rules are generic
/// JSON; deriving them from each schema comes with the edge runtime, and
/// until then the capability host's schema check is what catches bad
/// arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grammar {
    pub gbnf: String,
}

/// An answer: any text that does not start like a call. The first character
/// also excludes white space, because the engine trims before it decides
/// what the output is.
const ANSWER: &str = r#"answer ::= [^{ \t\n\r\x00] [^\x00]*
"#;

/// A call's envelope and JSON values, as llama.cpp's GBNF parser takes them.
const CALL: &str = r#"call ::= "{\"capability\":" name ",\"args\":" object "}"
object ::= "{" ws ( pair ( ws "," ws pair )* )? ws "}"
pair ::= string ws ":" ws value
value ::= string | number | "true" | "false" | "null" | object | array
array ::= "[" ws ( value ( ws "," ws value )* )? ws "]"
string ::= "\"" ( [^"\\\x00-\x1f] | "\\" ["\\/bfnrt] )* "\""
number ::= "-"? [0-9]+ ( "." [0-9]+ )?
ws ::= [ \t\n]*
"#;

impl Grammar {
    pub fn for_capabilities(specs: &[&CapabilitySpec]) -> Grammar {
        if specs.is_empty() {
            return Grammar {
                gbnf: format!("root ::= answer\n{ANSWER}"),
            };
        }
        let names: Vec<String> = specs
            .iter()
            .map(|spec| format!(r#""\"{}\"""#, spec.id.name))
            .collect();
        Grammar {
            gbnf: format!(
                "root ::= call | answer\n{ANSWER}name ::= {}\n{CALL}",
                names.join(" | ")
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(id: &str) -> CapabilitySpec {
        serde_json::from_value(serde_json::json!({
            "id": id,
            "summary": "",
            "args": {},
            "result": {},
            "effects": [],
        }))
        .unwrap()
    }

    #[test]
    fn an_answer_cannot_stand_in_for_a_call() {
        // With nothing to call there is no call rule at all, and an answer
        // still cannot open with a brace.
        let grammar = Grammar::for_capabilities(&[]);
        assert!(!grammar.gbnf.contains("call"));
        assert!(grammar.gbnf.starts_with("root ::= answer\n"));
        assert!(
            grammar
                .gbnf
                .contains(r"answer ::= [^{ \t\n\r\x00] [^\x00]*")
        );

        let (append, list) = (spec("notes.append@1"), spec("camera.list@1"));
        let grammar = Grammar::for_capabilities(&[&append, &list]);
        assert!(grammar.gbnf.starts_with("root ::= call | answer\n"));
        // The same answer rule: no brace and no white space up front, so
        // trimming an answer can never uncover a call.
        assert!(
            grammar
                .gbnf
                .contains(r"answer ::= [^{ \t\n\r\x00] [^\x00]*")
        );
        // A call names one of exactly these capabilities, as a JSON string.
        assert!(
            grammar
                .gbnf
                .contains(r#"name ::= "\"notes.append\"" | "\"camera.list\"""#)
        );
        assert!(
            grammar
                .gbnf
                .contains(r#"call ::= "{\"capability\":" name ",\"args\":" object "}""#)
        );
    }

    #[test]
    fn every_rule_a_grammar_uses_is_defined_once() {
        let append = spec("notes.append@1");
        for grammar in [
            Grammar::for_capabilities(&[]),
            Grammar::for_capabilities(&[&append]),
        ] {
            let defined: Vec<&str> = grammar
                .gbnf
                .lines()
                .map(|line| line.split_once(" ::= ").unwrap().0)
                .collect();
            for rule in [
                "root", "answer", "call", "name", "object", "pair", "value", "array", "string",
                "number", "ws",
            ] {
                let uses = grammar
                    .gbnf
                    .lines()
                    .filter(|line| {
                        let body = line.split_once(" ::= ").unwrap().1;
                        body.split(|c: char| !c.is_ascii_alphanumeric())
                            .any(|word| word == rule)
                    })
                    .count();
                let definitions = defined.iter().filter(|name| **name == rule).count();
                if uses > 0 || rule == "root" {
                    assert_eq!(definitions, 1, "{rule} in:\n{}", grammar.gbnf);
                }
            }
        }
    }
}
