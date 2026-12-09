use tokenizers::Tokenizer;

struct HFTokenizer {
    inner: Tokenizer,
}

fn load_tokenizer(path: &str) -> tokenizers::Result<Box<HFTokenizer>> {
    let tokenizer = Tokenizer::from_file(path)?;
    Ok(Box::new(HFTokenizer { inner: tokenizer }))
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
}

#[cxx::bridge(namespace = "hf")]
mod ffi {
    extern "Rust" {
        type HFTokenizer;

        fn load_tokenizer(path: &str) -> Result<Box<HFTokenizer>>;

        fn encode(self: &HFTokenizer, text: &str, add_special_tokens: bool) -> Result<Vec<u32>>;

        fn decode(self: &HFTokenizer, ids: &[u32], skip_special_tokens: bool) -> Result<String>;

        fn vocab_size(self: &HFTokenizer) -> usize;
    }
}
