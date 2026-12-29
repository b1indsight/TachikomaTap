//! Local models shared by all clients of a model-enabled daemon.
#![cfg(feature = "pyo3")]

mod full;
mod scheduler;
use anyhow::Result;
pub use full::{FullConfig, FullModels, Precision};
use pyo3::{ffi::c_str, prelude::*};
use tachikoma_core::{Embedder, Reranker, TextModels};

const MODEL: &str = "embeddinggemma2-f9972ac2-v1";

fn runtime_module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::from_code(
        py,
        c_str!(include_str!("tachikoma_runtime.py")),
        c_str!("tachikoma_runtime.py"),
        c_str!("tachikoma_runtime"),
    )
}

pub struct LocalModels(Py<PyAny>);

impl LocalModels {
    /// Load only from a directory populated by the verified preparation step.
    pub fn load(root: &str) -> Result<Self> {
        Python::attach(|py| {
            let module = runtime_module(py)?;
            Ok(Self(
                module.getattr("Runtime")?.call1((root, MODEL))?.unbind(),
            ))
        })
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
                .0
                .call_method1(py, "documents", (passages,))?
                .extract(py)?)
        })
    }

    fn query(&self, text: &str) -> Result<Vec<f32>> {
        Python::attach(|py| Ok(self.0.call_method1(py, "query", (text,))?.extract(py)?))
    }
}

impl Reranker for LocalModels {
    fn rerank(&self, text: &str, candidates: Vec<&str>) -> Result<Vec<f64>> {
        Python::attach(|py| {
            Ok(self
                .0
                .call_method1(py, "rerank", (text, candidates))?
                .extract(py)?)
        })
    }
}
