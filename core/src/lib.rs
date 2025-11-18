//! # Docfind Core Library
//!
//! This library provides core functionality for building and searching a compressed document index.
//! It uses FSST (Fast Static Symbol Table) compression for efficient string storage and FST
//! (Finite State Transducer) for fast keyword-based search.
//!
//! ## Features
//!
//! - **FSST Compression**: Efficiently compress document strings using FSST algorithm
//! - **Keyword Extraction**: Automatic keyword extraction using RAKE (Rapid Automatic Keyword Extraction)
//! - **Fuzzy Search**: Levenshtein distance-based fuzzy matching for search queries
//! - **Ranking**: Score-based document ranking for search results
//!
//! ## Example
//!
//! ```ignore
//! use docfind_core::{Document, build_index, search};
//!
//! let documents = vec![
//!     Document {
//!         title: "Rust Programming".to_string(),
//!         category: "Documentation".to_string(),
//!         href: "/docs/rust".to_string(),
//!         body: "Learn Rust programming language".to_string(),
//!         keywords: Some(vec!["rust".to_string()]),
//!     },
//! ];
//!
//! let index = build_index(documents)?;
//! let results = search(&index, "rust", 10)?;
//! ```

use serde::{Deserialize, Serialize};

#[cfg(any(feature = "cli", feature = "wasm", test))]
use std::collections::HashMap;

/// A minimal FSST-compressed vector of UTF-8 strings with random access.
///
/// `FsstStrVec` stores multiple strings in a compressed format using the FSST (Fast Static Symbol Table)
/// compression algorithm. It trains a compression dictionary on the input strings and stores both
/// the compressed data and the dictionary for later decompression.
///
/// # Compression Details
///
/// - Trains an FSST compressor on all input strings
/// - Stores each string independently for random access
/// - Maintains offsets for O(1) access to individual strings
/// - Preserves UTF-8 encoding through compression/decompression
///
/// # Memory Layout
///
/// - `dict_syms`: Symbol table (8 bytes per symbol)
/// - `dict_lens`: Length of each symbol
/// - `offsets`: Start position of each compressed string
/// - `data`: Concatenated compressed strings
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FsstStrVec {
	/// FSST symbol table stored as raw bytes for compact serialization.
	/// Each symbol is 8 bytes (u64) in little-endian format.
	dict_syms: Vec<[u8; 8]>,

	/// Length of each symbol in the dictionary.
	/// Used together with `dict_syms` to reconstruct the FSST decompressor.
	dict_lens: Vec<u8>,

	/// Offset positions in the compressed data for each string.
	/// `offsets[i]` points to the start of the i-th compressed string in `data`.
	offsets: Vec<u32>,

	/// Concatenated compressed string data.
	/// All compressed strings are stored sequentially in this buffer.
	data: Vec<u8>,
}

impl FsstStrVec {
	/// Creates a new `FsstStrVec` by training an FSST compressor on the provided strings.
	///
	/// This function trains an FSST compression dictionary on all input strings and then
	/// compresses each string individually, storing them in a format that allows random access.
	///
	/// # Arguments
	///
	/// * `strings` - A slice of string-like items to compress
	///
	/// # Returns
	///
	/// A new `FsstStrVec` containing the compressed strings and dictionary
	///
	/// # Examples
	///
	/// ```ignore
	/// let strings = vec!["hello", "world", "rust"];
	/// let vec = FsstStrVec::from_strings(&strings);
	/// assert_eq!(vec.len(), 3);
	/// ```
	///
	/// # Implementation Details
	///
	/// 1. Trains an FSST compressor on all input strings
	/// 2. Compresses each string independently
	/// 3. Stores offsets for O(1) random access
	/// 4. Converts symbol table to raw bytes for efficient serialization
	#[cfg(any(feature = "cli", test))]
	fn from_strings(strings: &[impl AsRef<str>]) -> Self {
		// 1) Train a compressor on the corpus.
		let sample: Vec<&[u8]> = strings.iter().map(|s| s.as_ref().as_bytes()).collect();
		let compressor = fsst::Compressor::train(&sample);

		// Keep dictionary for later decoding.
		let syms: Vec<fsst::Symbol> = compressor.symbol_table().to_vec();
		let lens: Vec<u8> = compressor.symbol_lengths().to_vec();

		// 2) Compress each string independently; store offsets + bytes.
		let mut offsets = Vec::with_capacity(strings.len());
		let mut data = Vec::new();
		for s in strings {
			offsets.push(data.len() as u32);
			let c = compressor.compress(s.as_ref().as_bytes());
			data.extend_from_slice(&c);
		}

		// 3) Store symbol table as raw bytes for compact serialization.
		let dict_syms: Vec<[u8; 8]> = syms
			.into_iter()
			.map(|sym| u64::to_le_bytes(sym.to_u64()))
			.collect();

		Self {
			dict_syms,
			dict_lens: lens,
			offsets,
			data,
		}
	}

	/// Returns the number of strings stored in this vector.
	///
	/// # Examples
	///
	/// ```ignore
	/// let vec = FsstStrVec::from_strings(&["a", "b", "c"]);
	/// assert_eq!(vec.len(), 3);
	/// ```
	pub fn len(&self) -> usize {
		self.offsets.len()
	}

	/// Retrieves and decompresses the string at the given index.
	///
	/// This method provides random access to individual strings by:
	/// 1. Looking up the compressed data range using stored offsets
	/// 2. Reconstructing the FSST decompressor from the stored dictionary
	/// 3. Decompressing the data back to UTF-8
	///
	/// # Arguments
	///
	/// * `i` - Index of the string to retrieve
	///
	/// # Returns
	///
	/// * `Some(String)` - The decompressed string if the index is valid
	/// * `None` - If the index is out of bounds
	///
	/// # Panics
	///
	/// Panics if the decompressed data is not valid UTF-8 (should never happen if
	/// the original input was UTF-8, as FSST preserves UTF-8 validity).
	///
	/// # Examples
	///
	/// ```ignore
	/// let vec = FsstStrVec::from_strings(&["hello", "world"]);
	/// assert_eq!(vec.get(0), Some("hello".to_string()));
	/// assert_eq!(vec.get(1), Some("world".to_string()));
	/// assert_eq!(vec.get(2), None);
	/// ```
	pub fn get(&self, i: usize) -> Option<String> {
		if i >= self.len() {
			return None;
		}
		let start = self.offsets[i] as usize;
		let end = if i + 1 < self.len() {
			self.offsets[i + 1] as usize
		} else {
			self.data.len()
		};
		let codes = &self.data[start..end];

		// Rebuild a Decompressor on-demand. (You can cache this in the struct if you
		// read frequently; it's cheap either way.)
		let syms: Vec<fsst::Symbol> = self
			.dict_syms
			.iter()
			.map(fsst::Symbol::from_slice)
			.collect();
		let decomp = fsst::Decompressor::new(&syms, &self.dict_lens);

		let bytes = decomp.decompress(codes);
		Some(String::from_utf8(bytes).expect("FSST preserves UTF-8 for UTF-8 input"))
	}
}

/// Represents a searchable document with metadata.
///
/// Each document contains textual content and metadata that will be indexed
/// for search. The document fields are stored in FSST-compressed format in the index.
///
/// # Fields
///
/// * `title` - The document's title (weighted highly in search ranking)
/// * `category` - The document's category for organization
/// * `href` - URL or path to the document
/// * `body` - The main content of the document
/// * `keywords` - Optional explicit keywords (given highest priority in ranking)
///
/// # Serialization
///
/// This struct uses camelCase for JSON serialization to match JavaScript conventions.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Document {
	/// The title of the document
	pub title: String,

	/// The category this document belongs to
	pub category: String,

	/// The hyperlink reference (URL or path) to this document
	pub href: String,

	/// The main body content of the document
	pub body: String,

	/// Optional explicit keywords for this document.
	/// These keywords receive the highest ranking score (100.0) during indexing.
	pub keywords: Option<Vec<String>>,
}

/// The main search index structure.
///
/// `Index` combines multiple data structures for efficient document search:
/// - FST (Finite State Transducer) for fast keyword lookup
/// - FSST-compressed storage for document strings
/// - Inverted index mapping keywords to documents with scores
///
/// # Structure
///
/// The index uses a two-level lookup:
/// 1. FST maps keyword → keyword index
/// 2. `keyword_to_documents` maps keyword index → list of (document index, score) pairs
/// 3. `document_strings` contains compressed document data
///
/// # Memory Layout
///
/// Document strings are stored sequentially in groups of 4:
/// - `document_index * 4 + 0`: title
/// - `document_index * 4 + 1`: category
/// - `document_index * 4 + 2`: href
/// - `document_index * 4 + 3`: body
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct Index {
	/// FST (Finite State Transducer) mapping keywords to their index positions.
	/// Stored as raw bytes for compact serialization.
	fst: Vec<u8>,

	/// FSST-compressed storage of all document strings.
	/// Contains title, category, href, and body for each document in sequence.
	document_strings: FsstStrVec,

	/// Inverted index mapping keyword indices to document references.
	/// Each entry contains (document_index, score) pairs sorted by score descending.
	keyword_to_documents: Vec<Vec<(usize, u8)>>,
}

impl Index {
	/// Deserializes an `Index` from a byte slice.
	///
	/// Uses the `postcard` format for efficient binary serialization.
	///
	/// # Arguments
	///
	/// * `bytes` - Serialized index data
	///
	/// # Returns
	///
	/// * `Ok(Index)` - Successfully deserialized index
	/// * `Err` - Deserialization error
	///
	/// # Examples
	///
	/// ```ignore
	/// let serialized = index.to_bytes()?;
	/// let index = Index::from_bytes(&serialized)?;
	/// ```
	pub fn from_bytes(bytes: &[u8]) -> Result<Self, Box<dyn std::error::Error>> {
		let index: Index = postcard::from_bytes(bytes)?;
		Ok(index)
	}

	/// Serializes this `Index` into a byte vector.
	///
	/// Uses the `postcard` format for efficient binary serialization.
	/// The resulting bytes can be embedded in WASM or saved to disk.
	///
	/// # Returns
	///
	/// * `Ok(Vec<u8>)` - Serialized index data
	/// * `Err` - Serialization error
	///
	/// # Examples
	///
	/// ```ignore
	/// let bytes = index.to_bytes()?;
	/// std::fs::write("index.bin", &bytes)?;
	/// ```
	pub fn to_bytes(&self) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
		Ok(postcard::to_allocvec(self)?)
	}
}

/// Builds a searchable index from a collection of documents.
///
/// This function performs the following steps:
/// 1. Extracts keywords from documents using RAKE (Rapid Automatic Keyword Extraction)
/// 2. Assigns scores to keywords based on their source:
///    - Explicit keywords: 100.0 (highest priority)
///    - Title keywords: 90.0
///    - Body keywords (single words): up to 5 words with RAKE scores
///    - Body keywords (two-word phrases): up to 3 phrases with RAKE scores
/// 3. Builds an FST for fast keyword lookup
/// 4. Creates an inverted index mapping keywords to documents
/// 5. Compresses all document strings using FSST
///
/// # Arguments
///
/// * `documents` - Vector of documents to index
///
/// # Returns
///
/// * `Ok(Index)` - Successfully built index
/// * `Err` - Error during index construction (e.g., FST building, file I/O for stop words)
///
/// # Keyword Extraction Details
///
/// - Uses English stop words list to filter common words
/// - Title keywords are extracted from whitespace-separated words
/// - Body keywords are extracted using RAKE algorithm with budget limits:
///   - Up to 5 single-word keywords
///   - Up to 3 two-word phrase keywords
/// - Keywords are normalized to lowercase and stripped of non-alphanumeric characters
///
/// # Examples
///
/// ```ignore
/// use docfind_core::{Document, build_index};
///
/// let documents = vec![
///     Document {
///         title: "Rust Guide".to_string(),
///         category: "Programming".to_string(),
///         href: "/rust-guide".to_string(),
///         body: "Learn Rust programming language".to_string(),
///         keywords: Some(vec!["rust".to_string()]),
///     },
/// ];
///
/// let index = build_index(documents)?;
/// ```
#[cfg(any(feature = "cli", test))]
pub fn build_index(documents: Vec<Document>) -> Result<Index, Box<dyn std::error::Error>> {
	use std::collections::HashSet;

	let sw = rake::StopWords::from_file(concat!(env!("CARGO_MANIFEST_DIR"), "/english.stop"))?;
	let rake = rake::Rake::new(sw.clone());

	let mut strings: Vec<&str> = Vec::new();
	let mut keywords_to_documents: HashMap<String, Vec<(&Document, f64)>> = HashMap::new();
	let mut doc_index_map: HashMap<&str, usize> = HashMap::new();

	for (doc_index, doc) in documents.iter().enumerate() {
		doc_index_map.insert(&doc.href, doc_index);
		strings.push(&doc.title);
		strings.push(&doc.category);
		strings.push(&doc.href);
		strings.push(&doc.body);

		let mut keyword_set: HashSet<String> = HashSet::new();
		let mut keywords: Vec<(String, f64)> = Vec::new();

		// Add explicit keywords from document metadata
		if let Some(kw) = &doc.keywords {
			for k in kw {
				let keyword = k
					.trim_matches(|c: char| !c.is_alphanumeric())
					.to_lowercase();
				if !keyword.is_empty() && !sw.contains(&keyword.clone()) && !keyword_set.contains(&keyword)
				{
					keywords.push((keyword.clone(), 100.0));
					keyword_set.insert(keyword.clone());
				}
			}
		}

		// add keywords from title
		let title_keywords = doc
			.title
			.split_whitespace()
			.map(|w| {
				w.trim_matches(|c: char| !c.is_alphanumeric())
					.to_lowercase()
			})
			.filter(|w| !w.is_empty() && !sw.contains(&w.clone()))
			.collect::<HashSet<String>>(); // deduplicate

		for tk in title_keywords {
			if !keyword_set.contains(&tk) {
				keywords.push((tk.clone(), 90.0));
				keyword_set.insert(tk.clone());
			}
		}

		let body_keywords = rake.run_fragments(vec![doc.body.as_str()]);
		let mut single_word_budget = 5;
		let mut double_word_budget = 3;

		for k in &body_keywords {
			let keyword = k.keyword.to_lowercase();

			// continue if keyword is already in title keywords
			if keyword_set.contains(&keyword) {
				continue;
			}

			let whitespace_count = k.keyword.matches(' ').count();

			if whitespace_count == 0 && single_word_budget > 0 {
				single_word_budget -= 1;
			} else if whitespace_count == 1 && double_word_budget > 0 {
				double_word_budget -= 1;
			} else {
				continue;
			}

			keywords.push((keyword.clone(), k.score));
			keyword_set.insert(keyword.clone());

			if single_word_budget == 0 && double_word_budget == 0 {
				break;
			}
		}

		for k in keywords.iter() {
			keywords_to_documents
				.entry(k.0.clone())
				.or_default()
				.push((doc, k.1));
		}
	}

	println!("Extracted {} unique keywords", keywords_to_documents.len());

	let mut fst_builder = fst::MapBuilder::memory();
	let mut keyword_to_documents: Vec<Vec<(usize, u8)>> = Vec::new();
	let mut keywords: Vec<String> = keywords_to_documents.keys().cloned().collect();
	keywords.sort();

	for (index, keyword) in keywords.iter().enumerate() {
		fst_builder.insert(keyword, index as u64)?;

		let mut doc_scores = keywords_to_documents.get(keyword).unwrap().clone();
		doc_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

		let entry = doc_scores
			.iter()
			.map(|(doc, score)| (doc_index_map[doc.href.as_str()], *score as u8))
			.collect::<Vec<(usize, u8)>>();

		keyword_to_documents.push(entry);
	}

	let fst = fst_builder.into_inner().unwrap();
	let document_strings = FsstStrVec::from_strings(&strings);

	Ok(Index {
		fst,
		document_strings,
		keyword_to_documents,
	})
}

/// Searches the index for documents matching the query.
///
/// This function performs fuzzy keyword-based search with the following features:
/// - Case-insensitive matching
/// - Levenshtein distance-based fuzzy matching (edit distance ≤ 1)
/// - Prefix matching for partial words
/// - Multi-word query support
/// - Score-based ranking
///
/// # Search Algorithm
///
/// 1. Parse query into individual words (normalized to lowercase, stripped of punctuation)
/// 2. For each query word, find matching keywords using:
///    - Levenshtein automaton (allows 1 character difference)
///    - Prefix matching (finds words starting with the query)
/// 3. Collect matching keywords, preferring shorter matches
/// 4. Aggregate document scores across all matching keywords
/// 5. Sort results by score (descending) and return top N documents
///
/// # Arguments
///
/// * `index` - The search index to query
/// * `query` - Search query string (can contain multiple words)
/// * `max_results` - Maximum number of results to return
///
/// # Returns
///
/// * `Ok(Vec<Document>)` - List of matching documents sorted by relevance
/// * `Err` - Error during search (e.g., FST error, decompression error)
///
/// # Scoring
///
/// Document scores are accumulated from all matching keywords. Higher scores indicate:
/// - More keyword matches
/// - Matches on higher-weighted keywords (explicit > title > body)
/// - Multiple occurrences of query terms
///
/// # Examples
///
/// ```ignore
/// use docfind_core::{build_index, search, Document};
///
/// let documents = vec![/* ... */];
/// let index = build_index(documents)?;
///
/// // Single word search
/// let results = search(&index, "rust", 10)?;
///
/// // Multi-word search
/// let results = search(&index, "rust programming", 10)?;
///
/// // Fuzzy search (finds "rust" even with typo)
/// let results = search(&index, "rast", 10)?;
/// ```
#[cfg(any(feature = "wasm", test))]
pub fn search(
	index: &Index,
	query: &str,
	max_results: usize,
) -> Result<Vec<Document>, Box<dyn std::error::Error>> {
	use fst::automaton::Levenshtein;
	use fst::map::OpBuilder;
	use fst::{Automaton, Streamer};
	use std::collections::HashSet;

	let map = fst::Map::new(&index.fst)?;

	let mut query_words: HashSet<String> = query
		.split_whitespace()
		.map(|w| {
			w.trim_matches(|c: char| !c.is_alphanumeric())
				.to_lowercase()
		})
		.filter(|w| !w.is_empty())
		.collect();

	query_words.insert(query.to_lowercase());

	let mut keywords: Vec<(String, u64)> = Vec::new();

	for query_word in query_words {
		use fst::automaton::Str;

		let lev = Levenshtein::new(query_word.as_str(), 1)?;
		let prefix = Str::new(query_word.as_str()).starts_with();

		let mut op = OpBuilder::new()
			.add(map.search(lev))
			.add(map.search(prefix))
			.union();

		while let Some((keyword, indexed_value)) = op.next() {
			let keyword_str = String::from_utf8(keyword.to_vec())?;
			let score = indexed_value.to_vec().get(0).unwrap().value;
			keywords.push((keyword_str, score));
		}
	}

	// Sort keywords by length (shorter first)
	keywords.sort_by_key(|(kw, _)| kw.len());

	let mut documents: HashMap<usize, u8> = HashMap::new();

	for (_, keyword_index) in keywords {
		let documents_matching_keyword = &index.keyword_to_documents[keyword_index as usize];

		for (document_index, score) in documents_matching_keyword {
			let entry = documents.entry(*document_index).or_insert(0);
			*entry = entry.saturating_add(*score);
		}
	}

	// sort documents by score (descending), then by document index (ascending) for stable ordering
	let mut documents: Vec<(usize, u8)> = documents.into_iter().collect();
	documents.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
	documents.truncate(max_results);

	let mut result: Vec<Document> = Vec::new();

	for (document_index, _score) in documents {
		let title = index
			.document_strings
			.get(document_index * 4)
			.ok_or_else(|| "Failed to get document title")?;
		let category = index
			.document_strings
			.get(document_index * 4 + 1)
			.ok_or_else(|| "Failed to get document category")?;
		let href = index
			.document_strings
			.get(document_index * 4 + 2)
			.ok_or_else(|| "Failed to get document href")?;
		let body = index
			.document_strings
			.get(document_index * 4 + 3)
			.ok_or_else(|| "Failed to get document body")?;

		let document = Document {
			title,
			category,
			href,
			body,
			keywords: None,
		};

		result.push(document);
	}

	Ok(result)
}

#[cfg(test)]
mod tests;
