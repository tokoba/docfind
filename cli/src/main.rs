//! # Docfind CLI
//!
//! Command-line tool for building document search indexes and embedding them into WebAssembly modules.
//!
//! This tool performs the following operations:
//! 1. Reads a JSON file containing documents
//! 2. Builds a searchable index using the docfind_core library
//! 3. Parses a pre-built WASM module (docfind_bg.wasm)
//! 4. Embeds the index data directly into the WASM module's memory
//! 5. Patches global variables to point to the embedded index
//! 6. Outputs the modified WASM module and JavaScript bindings
//!
//! ## Usage
//!
//! ```bash
//! docfind <documents.json> <outdir>
//! ```
//!
//! ## Arguments
//!
//! - `documents.json`: Path to JSON file containing array of Document objects
//! - `outdir`: Output directory for generated files (docfind.js and docfind_bg.wasm)
//!
//! ## Output
//!
//! The tool generates two files in the output directory:
//! - `docfind.js`: JavaScript bindings for the WASM module
//! - `docfind_bg.wasm`: Modified WASM module with embedded index data

use docfind_core::Document;
use std::io::Write;
use std::path::Path;
use std::{collections::HashMap, fs::File};
use wasm_encoder::{ConstExpr, DataSection, MemorySection, MemoryType};
use wasmparser::{Parser, Payload};

/// Represents a WASM data segment.
///
/// Data segments can be either passive (loaded on demand) or active (loaded at instantiation).
#[derive(Debug)]
enum WasmDataSegment {
	/// Passive data segment that can be loaded dynamically
	Passive(Vec<u8>),

	/// Active data segment that is loaded at module instantiation
	Active {
		/// Index of the memory to initialize
		memory_index: u32,

		/// Constant expression defining the offset in memory
		offset: ConstExpr,

		/// The actual data bytes
		data: Vec<u8>,

		/// Cached i32 constant offset value (if the offset is an i32.const)
		i32const_offset: Option<i32>,
	},
}

/// Represents different types of WASM sections we care about during processing.
///
/// We parse and reconstruct specific sections to embed the index data, while
/// passing through other sections unchanged.
#[derive(Debug)]
enum WasmSection {
	/// Data section containing data segments
	Data(Vec<WasmDataSegment>),

	/// Data count section (required when data section is present)
	DataCount(u32),

	/// Memory section defining linear memory
	Memory,

	/// Any other section that we pass through unchanged
	Raw {
		/// Section ID
		id: u8,

		/// Raw section bytes
		data: Vec<u8>,
	},
}

/// Converts a `wasmparser::ConstExpr` to a `wasm_encoder::ConstExpr`.
///
/// This function handles the most common constant expression types used in WASM:
/// - Integer constants (i32, i64)
/// - Float constants (f32, f64)
/// - Global references
/// - Null references
/// - Function references
///
/// # Arguments
///
/// * `expr` - The const expression to convert
///
/// # Returns
///
/// * `Ok(ConstExpr)` - Successfully converted expression
/// * `Err` - Error reading the expression operators
///
/// # Note
///
/// For unsupported operators, returns an empty raw ConstExpr
fn convert_const_expr(
	expr: &wasmparser::ConstExpr,
) -> Result<ConstExpr, Box<dyn std::error::Error>> {
	let mut ops_reader = expr.get_operators_reader();

	// We'll handle the most common cases
	if !ops_reader.eof() {
		let op = ops_reader.read()?;
		match op {
			wasmparser::Operator::I32Const { value } => return Ok(ConstExpr::i32_const(value)),
			wasmparser::Operator::I64Const { value } => return Ok(ConstExpr::i64_const(value)),
			wasmparser::Operator::F32Const { value } => {
				// Convert wasmparser Ieee32 to wasm_encoder Ieee32
				let f32_val = f32::from_bits(value.bits());
				return Ok(ConstExpr::f32_const(f32_val.into()));
			}
			wasmparser::Operator::F64Const { value } => {
				// Convert wasmparser Ieee64 to wasm_encoder Ieee64
				let f64_val = f64::from_bits(value.bits());
				return Ok(ConstExpr::f64_const(f64_val.into()));
			}
			wasmparser::Operator::GlobalGet { global_index } => {
				return Ok(ConstExpr::global_get(global_index));
			}
			wasmparser::Operator::RefNull { hty } => {
				// Convert heap type
				let heap_type = match hty {
					wasmparser::HeapType::Concrete(_) => wasm_encoder::HeapType::Concrete(0),
					_ => wasm_encoder::HeapType::Abstract {
						shared: false,
						ty: wasm_encoder::AbstractHeapType::Func,
					},
				};
				return Ok(ConstExpr::ref_null(heap_type));
			}
			wasmparser::Operator::RefFunc { function_index } => {
				return Ok(ConstExpr::ref_func(function_index));
			}
			_ => {
				// For other operators, use raw with empty bytes
				return Ok(ConstExpr::raw(vec![]));
			}
		}
	}

	Ok(ConstExpr::raw(vec![]))
}

/// Main entry point for the docfind CLI tool.
///
/// This function orchestrates the entire index building and WASM embedding process:
///
/// # Process Flow
///
/// 1. **Parse Command Line Arguments**
///    - Expects exactly 2 arguments: input JSON path and output directory
///
/// 2. **Build Search Index**
///    - Reads documents from JSON file
///    - Builds searchable index using `docfind_core::build_index`
///    - Serializes index to bytes using postcard format
///
/// 3. **Parse WASM Module**
///    - Reads embedded WASM module (docfind_bg.wasm)
///    - Extracts all sections (memory, data, exports, globals, etc.)
///    - Identifies INDEX_BASE and INDEX_LEN global variables
///    - Collects i32 global constant values
///
/// 4. **Calculate Memory Requirements**
///    - Determines current memory size in WASM pages (64KB each)
///    - Calculates additional pages needed for index data
///    - Computes base address for index in linear memory
///
/// 5. **Patch WASM Module**
///    - Increases memory size to accommodate index
///    - Adds new active data segment containing index bytes
///    - Patches existing data segments that contain INDEX_BASE/INDEX_LEN globals
///    - Increments data count section
///
/// 6. **Validate and Write Output**
///    - Validates the modified WASM module
///    - Writes JavaScript bindings to `docfind.js`
///    - Writes modified WASM to `docfind_bg.wasm`
///
/// # Arguments
///
/// Command line arguments (via `std::env::args`):
/// - `args[1]`: Path to input JSON file containing documents
/// - `args[2]`: Output directory path
///
/// # Returns
///
/// * `Ok(())` - Successfully built and embedded index
/// * `Err` - Error during processing (file I/O, parsing, validation, etc.)
///
/// # Errors
///
/// This function can return errors for:
/// - Invalid command line arguments
/// - File I/O errors (reading/writing files)
/// - JSON deserialization errors
/// - Index building errors
/// - WASM parsing/encoding errors
/// - WASM validation errors
///
/// # Example
///
/// ```bash
/// $ docfind ./documents.json ./output
/// Extracted 150 unique keywords
/// Index size: 52428 bytes
/// Indexing completed in: 125ms
/// WASM creation completed in: 45ms
/// ```
fn main() -> Result<(), Box<dyn std::error::Error>> {
	let args: Vec<String> = std::env::args().collect();

	if args.len() != 3 {
		eprintln!("Usage: {} <documents.json> <outdir>", args[0]);
		std::process::exit(1);
	}

	let input_path = &args[1];
	let output_dir = &args[2];
	let documents_file = File::open(input_path)?;
	let documents: Vec<Document> = serde_json::from_reader(documents_file)?;

	let start = std::time::Instant::now();
	let index = docfind_core::build_index(documents)?;
	let duration = start.elapsed();
	println!("Indexing completed in: {:?}", duration);

	let start = std::time::Instant::now();
	let mut sections: Vec<WasmSection> = Vec::new();

	let mut old_memory_page_count: u64 = 0;
	let mut index_base_global_index: Option<u32> = None;
	let mut index_len_global_index: Option<u32> = None;
	let mut i32_globals: HashMap<u32, i32> = HashMap::new();

	let docfind_js: &[u8] = include_bytes!("../../wasm/pkg/docfind.js");
	let docfind_bg_wasm: &[u8] = include_bytes!("../../wasm/pkg/docfind_bg.wasm");

	for payload in Parser::new(0).parse_all(docfind_bg_wasm) {
		let payload = payload?;

		// process i32 const data sections differently
		if let Payload::DataSection(reader) = payload {
			let mut data_segments: Vec<WasmDataSegment> = Vec::new();

			for data in reader {
				let data = data?;

				match data.kind {
					wasmparser::DataKind::Passive => {
						data_segments.push(WasmDataSegment::Passive(data.data.to_vec()));
					}
					wasmparser::DataKind::Active {
						memory_index,
						offset_expr,
					} => {
						let const_expr = convert_const_expr(&offset_expr)?;
						let i32const_offset = if let wasmparser::Operator::I32Const { value } =
							offset_expr.get_operators_reader().read()?
						{
							Some(value)
						} else {
							None
						};

						data_segments.push(WasmDataSegment::Active {
							memory_index,
							offset: const_expr,
							data: data.data.to_vec(),
							i32const_offset,
						});
					}
				}
			}

			sections.push(WasmSection::Data(data_segments));
		} else if let Payload::DataCountSection { count, .. } = payload {
			sections.push(WasmSection::DataCount(count));
		} else if let Payload::MemorySection(reader) = payload {
			for memory in reader {
				old_memory_page_count = memory?.initial as u64;
			}
			sections.push(WasmSection::Memory);
		} else {
			if let Some((id, data)) = payload.as_section() {
				sections.push(WasmSection::Raw {
					id,
					data: docfind_bg_wasm[data.start..data.end].to_vec(),
				});
			}

			match payload {
				Payload::ExportSection(reader) => {
					for export in reader {
						let export = export?;
						if export.name == "INDEX_BASE" {
							index_base_global_index = Some(export.index);
						} else if export.name == "INDEX_LEN" {
							index_len_global_index = Some(export.index);
						}
					}
				}
				Payload::GlobalSection(reader) => {
					for (idx, global) in reader.into_iter().enumerate() {
						let global = global?;
						let mut ops_reader = global.init_expr.get_operators_reader();

						if !ops_reader.eof() {
							if let Ok(wasmparser::Operator::I32Const { value }) = ops_reader.read() {
								i32_globals.insert(idx as u32, value);
							}
						}
					}
				}
				_ => {}
			}
		}
	}

	let index_base_global_index =
		index_base_global_index.expect("Could not find INDEX_BASE global index");
	let index_len_global_index =
		index_len_global_index.expect("Could not find INDEX_LEN global index");

	let index_base_global_address = i32_globals
		.get(&index_base_global_index)
		.expect("Could not find INDEX_BASE global value");

	let index_len_global_address = i32_globals
		.get(&index_len_global_index)
		.expect("Could not find INDEX_LEN global value");

	let raw_index: Vec<u8> = index.to_bytes()?; // will embed into wasm
	println!("Index size: {} bytes", raw_index.len());

	let new_memory_page_count = old_memory_page_count + (raw_index.len() as u64 / 0x10000) + 1;
	let index_base = old_memory_page_count * 0x10000;

	let mut encoder = wasm_encoder::Module::new();

	for section in sections {
		match section {
			WasmSection::DataCount(count) => {
				encoder.section(&wasm_encoder::DataCountSection { count: count + 1 });
			}
			WasmSection::Data(data_segments) => {
				let mut data_section = DataSection::new();

				for segment in data_segments {
					match segment {
						WasmDataSegment::Passive(data) => {
							data_section.passive(data.iter().copied());
						}
						WasmDataSegment::Active {
							memory_index,
							offset,
							data,
							i32const_offset,
						} => {
							if let Some(i32_offset) = i32const_offset {
								let start = i32_offset;
								let end = i32_offset + (data.len() as i32);

								// Patch the data if it contains the INDEX_BASE or INDEX_LEN addresses
								if index_base_global_address >= &start && index_base_global_address < &end {
									assert!(
										index_len_global_address >= &start && index_len_global_address < &end,
										"INDEX_LEN address not in data segment!"
									);

									let mut data = data;

									let base_relative_offset = (index_base_global_address - start) as usize;
									data[base_relative_offset..base_relative_offset + 4]
										.copy_from_slice(&(index_base as i32).to_le_bytes());

									let length_relative_offset = (index_len_global_address - start) as usize;
									data[length_relative_offset..length_relative_offset + 4]
										.copy_from_slice(&(raw_index.len() as i32).to_le_bytes());

									data_section.active(memory_index, &offset, data);
									continue;
								}
							}

							data_section.active(memory_index, &offset, data);
						}
					}
				}

				data_section.active(
					0,
					&ConstExpr::i32_const(index_base as i32),
					raw_index.iter().copied(),
				);

				encoder.section(&data_section);
			}
			WasmSection::Memory => {
				let mut new_memory_section = MemorySection::new();
				new_memory_section.memory(MemoryType {
					minimum: new_memory_page_count,
					maximum: None,
					memory64: false,
					shared: false,
					page_size_log2: None,
				});
				encoder.section(&new_memory_section);
			}
			WasmSection::Raw { id, data } => {
				encoder.section(&wasm_encoder::RawSection { id, data: &data });
			}
		}
	}

	let wasm_bytes = encoder.finish();
	wasmparser::Validator::new().validate_all(&wasm_bytes)?;

	let output_dir = Path::new(output_dir);
	std::fs::create_dir_all(output_dir)?;

	let mut output_js = File::create(output_dir.join("docfind.js"))?;
	output_js.write_all(docfind_js)?;

	let mut output_wasm = File::create(output_dir.join("docfind_bg.wasm"))?;
	output_wasm.write_all(&wasm_bytes)?;

	let duration = start.elapsed();
	println!("WASM creation completed in: {:?}", duration);

	Ok(())
}
