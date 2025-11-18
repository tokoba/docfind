//! # Docfind WASM Bindings
//!
//! WebAssembly bindings for the docfind search library.
//!
//! This module provides JavaScript-compatible bindings using `wasm-bindgen` to enable
//! document search functionality in web browsers. The search index is embedded directly
//! into the WASM module's linear memory for zero-copy access.
//!
//! ## Architecture
//!
//! The WASM module uses a special embedding technique:
//! 1. The CLI tool embeds the serialized index into the WASM binary
//! 2. `INDEX_BASE` and `INDEX_LEN` globals point to the embedded data
//! 3. On first search, the index is deserialized once and cached
//! 4. Subsequent searches reuse the cached index
//!
//! ## Usage from JavaScript
//!
//! ```javascript
//! import init, { search } from './docfind.js';
//!
//! await init();
//! const results = search("rust programming", 10);
//! console.log(results);
//! ```

use docfind_core::Index;
use std::sync::OnceLock;
use wasm_bindgen::prelude::*;

/// JavaScript console.log binding for debugging.
///
/// This allows Rust code to log messages to the browser's JavaScript console.
#[wasm_bindgen]
extern "C" {
	#[wasm_bindgen(js_namespace = console)]
	fn log(msg: &str);
}

/// Base address of the embedded search index in WASM linear memory.
///
/// This value is patched by the CLI tool during WASM module generation.
/// The placeholder value `0xdead_beef` is replaced with the actual memory address
/// where the index data begins.
///
/// # Safety
///
/// This static is mutable because it's patched during the WASM build process.
/// It should never be modified at runtime.
#[unsafe(no_mangle)]
pub static mut INDEX_BASE: u32 = 0xdead_beef;

/// Length of the embedded search index in bytes.
///
/// This value is patched by the CLI tool during WASM module generation.
/// The placeholder value `0xdead_beef` is replaced with the actual byte length
/// of the embedded index data.
///
/// # Safety
///
/// This static is mutable because it's patched during the WASM build process.
/// It should never be modified at runtime.
#[unsafe(no_mangle)]
pub static mut INDEX_LEN: u32 = 0xdead_beef;

/// Lazily initialized search index.
///
/// The index is deserialized from embedded WASM memory on first access and
/// cached for subsequent searches. Using `OnceLock` ensures thread-safe
/// initialization (though WASM is single-threaded, this provides safe initialization semantics).
static INDEX: OnceLock<Index> = OnceLock::new();

/// Searches the embedded document index for matching documents.
///
/// This function is exposed to JavaScript and provides the main search functionality.
/// On first call, it deserializes the embedded index from WASM memory. Subsequent
/// calls reuse the cached index.
///
/// # Arguments
///
/// * `query` - Search query string (can contain multiple words)
/// * `max_results` - Optional maximum number of results (defaults to 10)
///
/// # Returns
///
/// * `Ok(JsValue)` - JavaScript array of matching documents, each containing:
///   - `title`: Document title
///   - `category`: Document category
///   - `href`: Document URL/path
///   - `body`: Document content
/// * `Err(JsValue)` - Error message if search fails
///
/// # Features
///
/// - **Fuzzy matching**: Tolerates typos using Levenshtein distance
/// - **Case-insensitive**: Normalizes queries and keywords
/// - **Multi-word queries**: Supports searching for multiple terms
/// - **Ranked results**: Returns most relevant documents first
///
/// # Examples (JavaScript)
///
/// ```javascript
/// // Single word search
/// const results = search("rust", 5);
///
/// // Multi-word search with default limit
/// const results = search("rust programming");
///
/// // Search with custom limit
/// const results = search("web development", 20);
/// ```
///
/// # Performance
///
/// - First call: ~10-50ms (index deserialization)
/// - Subsequent calls: ~1-5ms (cached index)
/// - Memory overhead: Index size (typically 50-500KB for moderate document sets)
#[wasm_bindgen]
pub fn search(query: &str, max_results: Option<usize>) -> Result<JsValue, JsValue> {
	let index = INDEX.get_or_init(|| {
		let raw_index =
			unsafe { std::slice::from_raw_parts(INDEX_BASE as *const u8, INDEX_LEN as usize) };
		Index::from_bytes(raw_index).expect("Failed to deserialize index")
	});

	let result = docfind_core::search(index, query, max_results.unwrap_or(10))
		.map_err(|e| JsValue::from_str(&format!("Search failed: {}", e)))?;

	serde_wasm_bindgen::to_value(&result)
		.map_err(|e| JsValue::from_str(&format!("Failed to convert results to JS: {}", e)))
}
