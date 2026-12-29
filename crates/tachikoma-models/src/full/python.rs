//! Python object creation and access stay on the inference thread.

use super::{FullConfig, Precision};
use pyo3::{ffi::c_str, prelude::*, types::PyList};
use tachikoma_core::models::{ModalityPart, ModelError, SummarizationBatch};

pub(super) struct Runtime(Py<PyAny>);

impl Drop for Runtime {
    fn drop(&mut self) {
        // Without the GIL PyO3 defers decref until a future attach, which may
        // never happen after the daemon drops its last runtime handle.
        Python::attach(|py| std::mem::replace(&mut self.0, py.None()).drop_ref(py));
    }
}

/// Pack PCM as native f32 bytes to avoid a Python object per sample.
fn append(list: &Bound<'_, PyList>, part: &ModalityPart) -> PyResult<()> {
    match part {
        ModalityPart::Text(text) => list.append(("text", text)),
        ModalityPart::Image { mime_type, bytes } => {
            list.append(("image", mime_type, bytes.as_slice()))
        }
        ModalityPart::Audio {
            sample_rate,
            channels,
            pcm,
        } => {
            let bytes: Vec<u8> = pcm.iter().flat_map(|x| x.to_ne_bytes()).collect();
            list.append(("audio", *sample_rate, *channels, bytes))
        }
        ModalityPart::VideoFrames {
            width,
            height,
            fps,
            frames,
        } => {
            let frames: Vec<_> = frames.iter().map(Vec::as_slice).collect();
            list.append(("video", *width, *height, *fps, frames))
        }
    }
}

fn parts<'py>(py: Python<'py>, input: &[ModalityPart]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for part in input {
        append(&list, part)?;
    }
    Ok(list)
}

impl Runtime {
    pub fn load(config: FullConfig, resident: usize) -> Result<Self, ModelError> {
        Python::attach(|py| -> PyResult<Self> {
            crate::runtime_module(py)?;
            let module = PyModule::from_code(
                py,
                c_str!(include_str!("../omni.py")),
                c_str!("omni.py"),
                c_str!("tachikoma_omni"),
            )?;
            Ok(Self(
                module
                    .getattr("OmniRuntime")?
                    .call1((
                        config.embed,
                        config.rerank,
                        config.instruct,
                        matches!(config.precision, Precision::Bf16),
                        resident,
                        config.image_tokens,
                        config.max_new_tokens,
                        config.rerank_tokens,
                    ))?
                    .unbind(),
            ))
        })
        .map_err(|e| ModelError::Load(e.to_string()))
    }

    fn call<T>(
        &self,
        operation: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>,
    ) -> Result<T, ModelError> {
        Python::attach(|py| {
            operation(self.0.bind(py)).map_err(|e| {
                if e.is_instance_of::<pyo3::exceptions::PyValueError>(py) {
                    ModelError::Invalid(e.to_string())
                } else {
                    ModelError::Inference(e.to_string())
                }
            })
        })
    }

    pub fn embed(&self, input: Vec<ModalityPart>) -> Result<Vec<f32>, ModelError> {
        self.call(|model| {
            model
                .call_method1("embed", (parts(model.py(), &input)?,))?
                .extract()
        })
    }

    pub fn rerank(&self, query: String, candidates: Vec<String>) -> Result<Vec<f64>, ModelError> {
        self.call(|model| model.call_method1("rerank", (query, candidates))?.extract())
    }

    pub fn caption(&self, input: Vec<ModalityPart>) -> Result<String, ModelError> {
        self.call(|model| {
            model
                .call_method1("generate", (parts(model.py(), &input)?, false))?
                .extract()
        })
    }

    pub fn summary(&self, batch: &SummarizationBatch) -> Result<String, ModelError> {
        self.call(|model| {
            let list = PyList::empty(model.py());
            let session =
                serde_json::json!({"namespace":batch.namespace,"session_id":batch.session_id});
            list.append(("text", session.to_string()))?;
            for (entry, media) in &batch.entries {
                list.append(("text", format!("\n{}", serde_json::json!(entry))))?;
                for part in media {
                    append(&list, part)?;
                }
            }
            model.call_method1("generate", (list, true))?.extract()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FullModels, scheduler::Scheduler};
    use tachikoma_core::{Entry, models::*};

    /// Record the actual PyO3 arguments without installing torch for Rust unit tests.
    async fn recording_models() -> FullModels {
        let scheduler = Scheduler::start(3, || {
            Python::attach(|py| {
                let code = c_str!(
                    r#"
class Recorder:
    def embed(self, parts):
        i = [
            [('text', 'task: search result | query: chart')],
            [('text', 'title: none | text: chart')],
            [('text', 'title: Graph | text: chart')],
            [('text', 'chart'), ('image', 'image/png', b'png')],
            [('image', 'image/png', b'png')],
        ].index(parts)
        return [0.] * i + [1.] + [0.] * (767-i)

    def rerank(self, query, candidates):
        assert query == 'chart' and candidates == ['graph', 'tag']
        return [0.1, 0.8]

    def generate(self, parts, summary):
        import json
        image = ('image', 'image/png', b'png')
        if summary:
            assert parts[-1] == image and json.loads(parts[1][1])['content'] == 'chart'
            return json.dumps(dict(title='T', summary_markdown='chart', tags=[],
                source_entry_ids=[json.loads(parts[1][1])['entry_id']]))
        assert parts == [image, ('text','hint')]
        return '{"caption_markdown":"graph","extracted_tags":["tag"]}'
"#
                );
                let module =
                    PyModule::from_code(py, code, c_str!("record.py"), c_str!("record")).unwrap();
                Ok(Runtime(
                    module
                        .getattr("Recorder")
                        .unwrap()
                        .call0()
                        .unwrap()
                        .unbind(),
                ))
            })
        })
        .await
        .unwrap();
        FullModels {
            model_id: "test".into(),
            scheduler,
        }
    }

    #[tokio::test]
    async fn model_arguments_and_results_cross_the_worker_boundary() {
        let models = recording_models().await;
        let image = ModalityPart::Image {
            mime_type: "image/png".into(),
            bytes: b"png".to_vec(),
        };
        let text = ModalityPart::Text("chart".into());
        let input = |parts| ModalityInput {
            title: Some("Graph".into()),
            parts,
        };
        assert_eq!(
            models.embed_query(input(vec![text.clone()])).await.unwrap()[0],
            1.
        );
        let docs = models
            .embed_documents(
                vec![
                    ModalityInput {
                        title: None,
                        parts: vec![text.clone()],
                    },
                    input(vec![text.clone()]),
                    input(vec![text, image.clone()]),
                    input(vec![image.clone()]),
                ],
                Priority::Save,
            )
            .await
            .unwrap();
        for (i, v) in docs.iter().enumerate() {
            assert_eq!(v[i + 1], 1.);
        }
        let caption = models
            .describe_media(image.clone(), Some("hint".into()), Priority::Interactive)
            .await
            .unwrap();
        assert_eq!(
            models
                .rerank(
                    "chart".into(),
                    vec![caption.caption_markdown, caption.extracted_tags[0].clone()]
                )
                .await
                .unwrap(),
            [0.1, 0.8]
        );
        let entry = Entry {
            entry_id: "b5b16e5a-b04d-4d37-aab9-fbb73439d077".parse().unwrap(),
            topic: "design".into(),
            key: "color".into(),
            agent_id: "planner".into(),
            content: "chart".into(),
            tags: vec![],
            version: 1,
            session_cursor: 1,
            expires_at: "2030-01-01T00:00:00Z".parse().unwrap(),
        };
        let id = entry.entry_id;
        let batch = SummarizationBatch {
            namespace: "test".into(),
            session_id: "demo".into(),
            entries: vec![(entry, vec![image])],
        };
        assert!(crate::full::parse_summary(r#"{"title":"t","summary_markdown":"s","tags":[],"source_entry_ids":["00000000-0000-0000-0000-000000000000"]}"#,&batch).is_err());
        assert_eq!(
            models
                .summarize_blackboard(batch)
                .await
                .unwrap()
                .source_entry_ids,
            [id]
        );
    }
}
