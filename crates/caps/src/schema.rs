//! Just enough JSON Schema to check a call's arguments: an object with typed
//! properties, required names and nothing extra.

use serde_json::Value;

pub fn check(schema: &Value, args: &Value) -> Result<(), String> {
    let Some(given) = args.as_object() else {
        return Err("arguments must be an object".to_string());
    };
    let properties = schema.get("properties").and_then(Value::as_object);
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for name in required.iter().filter_map(Value::as_str) {
            if !given.contains_key(name) {
                return Err(format!("missing `{name}`"));
            }
        }
    }
    for (name, value) in given {
        let Some(property) = properties.and_then(|p| p.get(name)) else {
            return Err(format!("unknown argument `{name}`"));
        };
        if let Some(allowed) = property.get("enum").and_then(Value::as_array)
            && !allowed.contains(value)
        {
            let names: Vec<String> = allowed
                .iter()
                .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_string))
                .collect();
            return Err(format!("`{name}` is one of {}", names.join(", ")));
        }
        let Some(expected) = property.get("type").and_then(Value::as_str) else {
            continue;
        };
        let matches = match expected {
            "string" => value.is_string(),
            "integer" => value.is_i64() || value.is_u64(),
            "number" => value.is_number(),
            "boolean" => value.is_boolean(),
            "array" => value.is_array(),
            "object" => value.is_object(),
            _ => true,
        };
        if !matches {
            return Err(format!("`{name}` must be {expected}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_closed_set_takes_only_its_choices() {
        let schema = json!({
            "type": "object",
            "properties": { "camera": { "type": "string", "enum": ["kitchen", "porch"] } },
            "required": ["camera"],
        });
        assert!(check(&schema, &json!({ "camera": "porch" })).is_ok());
        assert_eq!(
            check(&schema, &json!({ "camera": "garage" })),
            Err("`camera` is one of kitchen, porch".to_string())
        );
    }
}
