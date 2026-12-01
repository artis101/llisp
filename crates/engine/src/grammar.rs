use llisp_core::CapabilitySpec;
use serde_json::Value;

/// A decoding grammar built from one policy's capabilities. Under it the
/// model can write an answer or a call to one of exactly these capabilities.
///
/// A call is real JSON: `{"capability":<one of the names>,"args":<object>}`.
/// An answer cannot open with `{`, nor with a space, tab or line break that
/// trimming would remove to uncover one. Each capability's arguments follow
/// its schema as far as the schema says: the properties it names, required
/// ones first, a closed set's choices, a string's pattern, a number's form.
/// What a schema leaves open is any JSON, and the capability host's schema
/// check still catches the rest.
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
const JSON: &str = r#"object ::= "{" ws ( pair ( ws "," ws pair )* )? ws "}"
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
        let mut rules = Rules::default();
        let calls: Vec<String> = specs
            .iter()
            .enumerate()
            .map(|(index, spec)| {
                let rule = format!("call{index}");
                let args = rules.value(&format!("args{index}"), &spec.args, true);
                rules.define(
                    &rule,
                    format!(
                        r#""{{\"capability\":\"{}\",\"args\":" {args} "}}""#,
                        spec.id.name
                    ),
                );
                rule
            })
            .collect();
        Grammar {
            gbnf: format!(
                "root ::= call | answer\n{ANSWER}call ::= {}\n{}{JSON}",
                calls.join(" | "),
                rules.text
            ),
        }
    }
}

/// The rules derived from schemas, written as they are made.
#[derive(Default)]
struct Rules {
    text: String,
}

impl Rules {
    fn define(&mut self, name: &str, body: String) {
        self.text.push_str(&format!("{name} ::= {body}\n"));
    }

    /// The rule for a value of `schema`, named `name` when it needs a rule
    /// of its own. An object at the top is always an object.
    fn value(&mut self, name: &str, schema: &Value, object: bool) -> String {
        if let Some(choices) = schema.get("enum").and_then(Value::as_array) {
            let literals: Vec<String> = choices.iter().map(|c| literal(&c.to_string())).collect();
            if !literals.is_empty() {
                self.define(name, literals.join(" | "));
                return name.to_string();
            }
        }
        let kind = schema.get("type").and_then(Value::as_str);
        match kind {
            Some("object") | None if object || schema.get("properties").is_some() => {
                self.object(name, schema)
            }
            Some("string") => match schema.get("pattern").and_then(Value::as_str).and_then(pattern) {
                Some(inner) => {
                    self.define(name, format!(r#""\"" {inner} "\"""#));
                    name.to_string()
                }
                None => "string".to_string(),
            },
            Some("integer") => r#"( "-"? [0-9]+ )"#.to_string(),
            Some("number") => "number".to_string(),
            Some("boolean") => r#"( "true" | "false" )"#.to_string(),
            Some("array") => "array".to_string(),
            _ => "value".to_string(),
        }
    }

    /// An object with the properties a schema names, required ones first,
    /// each in the schema's order; the others may follow. A schema that
    /// names none, or requires none, takes any object.
    fn object(&mut self, name: &str, schema: &Value) -> String {
        let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
            return "object".to_string();
        };
        let required: Vec<&str> = schema
            .get("required")
            .and_then(Value::as_array)
            .map(|list| list.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        if properties.is_empty() || required.is_empty() {
            return "object".to_string();
        }
        let mut pair = |key: &str, index: usize| {
            let value = self.value(&format!("{name}-{index}"), &properties[key], false);
            format!(r#"{} ws ":" ws {value}"#, literal(&format!("\"{key}\"")))
        };
        let mut parts = Vec::new();
        let ordered = properties
            .keys()
            .filter(|key| required.contains(&key.as_str()))
            .chain(properties.keys().filter(|key| !required.contains(&key.as_str())));
        for (index, key) in ordered.enumerate() {
            let written = pair(key, index);
            parts.push(match (index, required.contains(&key.as_str())) {
                (0, _) => written,
                (_, true) => format!(r#"ws "," ws {written}"#),
                (_, false) => format!(r#"( ws "," ws {written} )?"#),
            });
        }
        self.define(name, format!(r#""{{" ws {} ws "}}""#, parts.join(" ")));
        name.to_string()
    }
}

/// Text as a GBNF literal.
fn literal(text: &str) -> String {
    let escaped: String = text
        .chars()
        .map(|c| match c {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            c => c.to_string(),
        })
        .collect();
    format!("\"{escaped}\"")
}

/// A schema's `pattern`, as the inside of a string, when it is plain
/// enough to say exactly: literal characters, classes, groups,
/// alternatives and `?`, `*`, `+`. Anchors are implied. Anything else, or
/// a character a JSON string would have to escape, is not taken.
fn pattern(regex: &str) -> Option<String> {
    let body = regex.strip_prefix('^').unwrap_or(regex);
    let body = body.strip_suffix('$').unwrap_or(body);
    let mut out: Vec<String> = Vec::new();
    let mut chars = body.chars();
    while let Some(c) = chars.next() {
        match c {
            '[' => {
                let mut class = String::from("[");
                loop {
                    let next = chars.next()?;
                    if matches!(next, '\\' | '"') {
                        return None;
                    }
                    class.push(next);
                    if next == ']' {
                        break;
                    }
                }
                out.push(class);
            }
            '(' | ')' | '|' | '?' | '*' | '+' => out.push(c.to_string()),
            '\\' | '"' | '.' | '{' | '}' | '^' | '$' => return None,
            c if c.is_control() => return None,
            c => out.push(literal(&c.to_string())),
        }
    }
    Some(format!("( {} )", out.join(" ")))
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
        // A call names one of exactly these capabilities, as a JSON string,
        // and a schema that says nothing takes any object.
        assert!(grammar.gbnf.contains("call ::= call0 | call1\n"));
        assert!(grammar.gbnf.contains(
            r#"call0 ::= "{\"capability\":\"notes.append\",\"args\":" object "}""#
        ));
    }

    #[test]
    fn arguments_follow_the_schema() {
        let mut zoom = spec("image.zoom@1");
        zoom.args = serde_json::json!({
            "type": "object",
            "properties": {
                "image": { "type": "string" },
                "sectors": { "type": "string", "pattern": "^[A-F][1-6]( [A-F][1-6])?$" },
                "camera": { "type": "string", "enum": ["kitchen", "porch"] },
                "x": { "type": "integer" },
                "label": { "type": "string" },
            },
            "required": ["image", "sectors", "camera", "x"],
        });
        let grammar = Grammar::for_capabilities(&[&zoom]);
        let gbnf = &grammar.gbnf;
        // Required first, in order; the rest may follow.
        assert!(gbnf.contains(
            r#"args0 ::= "{" ws "\"camera\"" ws ":" ws args0-0 ws "," ws "\"image\"" ws ":" ws string ws "," ws "\"sectors\"" ws ":" ws args0-2 ws "," ws "\"x\"" ws ":" ws ( "-"? [0-9]+ ) ( ws "," ws "\"label\"" ws ":" ws string )? ws "}""#
        ), "{gbnf}");
        assert!(gbnf.contains(r#"args0-0 ::= "\"kitchen\"" | "\"porch\"""#), "{gbnf}");
        assert!(
            gbnf.contains(r#"args0-2 ::= "\"" ( [A-F] [1-6] ( " " [A-F] [1-6] ) ? ) "\"""#),
            "{gbnf}"
        );
        // The engine's parser takes it.
        assert!(pattern("^a.b$").is_none());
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
