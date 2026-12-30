//! Local models shared by all clients of a model-enabled daemon.
#![cfg(feature = "pyo3")]

mod full;
mod scheduler;
use anyhow::Result;
pub use full::{FullConfig, FullModels, Precision};
use pyo3::{ffi::c_str, prelude::*};
use std::sync::{Arc, LazyLock};
use tachikoma_core::{Embedder, Reranker, TextModels, models::ModelError};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// One set of weights per process, including the synchronous evaluation path.
static MODEL_SLOT: LazyLock<Arc<Semaphore>> = LazyLock::new(|| Arc::new(Semaphore::new(1)));

const MODEL: &str = "embeddinggemma2-f9972ac2-v1";

fn runtime_module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::from_code(
        py,
        c_str!(include_str!("tachikoma_runtime.py")),
        c_str!("tachikoma_runtime.py"),
        c_str!("tachikoma_runtime"),
    )
}

/// Drop Python references and collect any module cycles before releasing
/// the process slot. An exception traceback can also retain partial weights.
fn collect_cycles(py: Python<'_>) {
    if let Err(error) = py.import("gc").and_then(|gc| gc.call_method0("collect")) {
        error.write_unraisable(py, None);
    }
}

fn load_python<T>(load: impl FnOnce(Python<'_>) -> PyResult<T>) -> Result<T, ModelError> {
    Python::attach(|py| {
        load(py).map_err(|error| {
            let message = error.to_string();
            drop(error);
            collect_cycles(py);
            ModelError::Load(message)
        })
    })
}

fn release_model(model: &mut Py<PyAny>) {
    Python::attach(|py| {
        std::mem::replace(model, py.None()).drop_ref(py);
        collect_cycles(py);
    });
}

pub struct LocalModels {
    model: Py<PyAny>,
    _slot: OwnedSemaphorePermit,
}

impl Drop for LocalModels {
    fn drop(&mut self) {
        release_model(&mut self.model);
    }
}

impl LocalModels {
    /// Load only from a directory populated by the verified preparation step.
    pub fn load(root: &str) -> Result<Self> {
        let slot = MODEL_SLOT
            .clone()
            .try_acquire_owned()
            .map_err(|_| ModelError::Busy)?;
        let model = load_python(|py| {
            Ok(runtime_module(py)?
                .getattr("Runtime")?
                .call1((root, MODEL))?
                .unbind())
        })?;
        Ok(Self { model, _slot: slot })
    }
}

impl TextModels for LocalModels {}

impl Embedder for LocalModels {
    fn model_id(&self) -> &'static str {
        MODEL
    }

    fn documents(&self, passages: Vec<(&str, &str)>) -> Result<Vec<Vec<f32>>> {
        Python::attach(|py| {
            Ok(self
                .model
                .call_method1(py, "documents", (passages,))?
                .extract(py)?)
        })
    }

    fn query(&self, text: &str) -> Result<Vec<f32>> {
        Python::attach(|py| Ok(self.model.call_method1(py, "query", (text,))?.extract(py)?))
    }
}

/// Mirror the pinned formatter's validate_ranking check before clipping or
/// crossing into Python. The adapter also checks the final formatted inputs.
fn validate_jina_text(text: &str) -> Result<(), ModelError> {
    const RESERVED: [&str; 5] = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|rerank_token|>",
        "<|embed_token|>",
    ];
    if RESERVED.iter().any(|marker| text.contains(marker)) {
        return Err(ModelError::Invalid(
            "Reserved Jina conversation or embedding token".into(),
        ));
    }
    Ok(())
}

impl Reranker for LocalModels {
    fn rerank(&self, text: &str, candidates: Vec<&str>) -> Result<Vec<f64>> {
        validate_jina_text(text)?;
        for candidate in &candidates {
            validate_jina_text(candidate)?;
        }
        Python::attach(|py| {
            Ok(self
                .model
                .call_method1(py, "rerank", (text, candidates))?
                .extract(py)?)
        })
    }
}

#[test]
fn text_adapter_checks_originals_before_python() {
    // No callable Python ranker. Reaching Python would return an attribute
    // error instead of the adapter's input error.
    let models = LocalModels {
        model: Python::attach(|py| py.None()),
        _slot: Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap(),
    };
    for marker in [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|rerank_token|>",
        "<|embed_token|>",
    ] {
        let tail = format!("{}{marker}", "x".repeat(32768));
        for (query, docs) in [
            ("q", vec!["ok", tail.as_str()]),
            (tail.as_str(), vec!["ok"]),
        ] {
            let error = models.rerank(query, docs).unwrap_err();
            assert!(matches!(
                error.downcast_ref::<ModelError>(),
                Some(ModelError::Invalid(_))
            ));
        }
    }
}
