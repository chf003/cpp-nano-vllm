use minijinja::{Environment, Value, context};
use serde_json::{Map, Value as JsonValue};
use std::{fs, io::ErrorKind, path::Path};
use tokenizers::Tokenizer;

struct HFTokenizer {
    inner: Tokenizer,
    eos_token_id: u32,
    templates: Environment<'static>,
}

fn load_tokenizer(model_dir: &str) -> tokenizers::Result<Box<HFTokenizer>> {
    let path = Path::new(model_dir);
    // suppose path be directory to tokenizer or path of tokenizer.json file
    let tokenizer_path = if path.is_dir() {
        path.join("tokenizer.json")
    } else {
        path.to_path_buf()
    };
    let model_dir = tokenizer_path.parent().unwrap();

    // load tokenizer.json
    let inner = Tokenizer::from_file(&tokenizer_path)?;

    // load tokenizer_config.json
    let tokenizer_config = fs::read_to_string(&model_dir.join("tokenizer_config.json"))?;
    let config: Map<String, JsonValue> = serde_json::from_str(tokenizer_config.as_str())?;

    let eos_token = config
        .get("eos_token")
        .and_then(JsonValue::as_str)
        .ok_or("Missing or invalid eos_token: expected a string")?;
    let eos_token_id = inner
        .token_to_id(eos_token)
        .ok_or("Configured EOS token is missing from the vocabulary")?;

    let mut templates = Environment::new();
    // Qwen3's template calls Python string methods such as .strip() and .split().
    templates.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    templates.add_function(
        "raise_exception",
        |message: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                message,
            ))
        },
    );

    // override chat template if exists
    let source = match read_optional_file(&model_dir.join("chat_template.jinja"))? {
        Some(source) => source,
        None => match config.get("chat_template") {
            Some(JsonValue::String(source)) => source.clone(),
            _ => {
                return Err(
                    "chat_template must be a string; named templates are not supported".into(),
                );
            }
        },
    };
    templates.add_template_owned("chat", source)?;

    Ok(Box::new(HFTokenizer {
        inner,
        eos_token_id,
        templates,
    }))
}

fn read_optional_file(path: &Path) -> tokenizers::Result<Option<String>> {
    match fs::read_to_string(path) {
        Ok(source) => Ok(Some(source)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

impl HFTokenizer {
    fn encode(&self, text: &str, add_special_tokens: bool) -> tokenizers::Result<Vec<u32>> {
        let encoding = self.inner.encode(text, add_special_tokens)?;

        Ok(encoding.get_ids().to_vec())
    }

    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> tokenizers::Result<String> {
        self.inner.decode(ids, skip_special_tokens)
    }

    fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    fn apply_chat_template(
        &self,
        messages: &[ffi::ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> tokenizers::Result<String> {
        let messages: Vec<_> = messages
            .iter()
            .map(|message| {
                context! {
                    role => message.role.as_str(),
                    content => message.content.as_str(),
                }
            })
            .collect();
        let template = self.templates.get_template("chat")?;
        Ok(template.render(context! {
            messages,
            add_generation_prompt,
            enable_thinking,
        })?)
    }
}

#[cxx::bridge(namespace = "hf")]
mod ffi {
    struct ChatMessage {
        role: String,
        content: String,
    }

    extern "Rust" {
        type HFTokenizer;

        fn load_tokenizer(model_dir: &str) -> Result<Box<HFTokenizer>>;

        fn encode(self: &HFTokenizer, text: &str, add_special_tokens: bool) -> Result<Vec<u32>>;

        fn decode(self: &HFTokenizer, ids: &[u32], skip_special_tokens: bool) -> Result<String>;

        fn vocab_size(self: &HFTokenizer) -> usize;

        fn eos_token_id(self: &HFTokenizer) -> u32;

        fn apply_chat_template(
            self: &HFTokenizer,
            messages: &[ChatMessage],
            add_generation_prompt: bool,
            enable_thinking: bool,
        ) -> Result<String>;
    }
}
