//! Python object creation and access stay on the inference thread.

use super::{FullConfig, Precision};
use pyo3::{ffi::c_str, prelude::*, types::PyList};
use tachikoma_core::models::{ModalityPart, ModelError, SummarizationBatch};

/// Remaining decoded pixels and PNG metadata bytes, in that order.
type ImageAllowance = (usize, usize);

pub(super) struct Runtime {
    model: Py<PyAny>,
    invalid_input: Py<PyAny>,
    context_limit: Py<PyAny>,
}

impl Drop for Runtime {
    fn drop(&mut self) {
        crate::release_model(&mut self.model);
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
            let indices: Vec<_> = super::input::video_indices(frames.len(), *fps).collect();
            let sampled: Vec<_> = indices.iter().map(|&i| frames[i].as_slice()).collect();
            list.append((
                "video",
                *width,
                *height,
                *fps,
                frames.len(),
                indices,
                sampled,
            ))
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
        crate::load_python(|py| {
            crate::runtime_module(py)?;
            PyModule::from_code(
                py,
                c_str!(include_str!("../tachikoma_images.py")),
                c_str!("tachikoma_images.py"),
                c_str!("tachikoma_images"),
            )?;
            let module = PyModule::from_code(
                py,
                c_str!(include_str!("../omni.py")),
                c_str!("omni.py"),
                c_str!("tachikoma_omni"),
            )?;
            Ok(Self {
                invalid_input: module.getattr("InvalidInput")?.unbind(),
                context_limit: module.getattr("ContextLimit")?.unbind(),
                model: module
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
            })
        })
    }

    fn call<T>(
        &self,
        operation: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>,
    ) -> Result<T, ModelError> {
        Python::attach(|py| {
            operation(self.model.bind(py)).map_err(|e| {
                if e.is_instance(py, self.context_limit.bind(py)) {
                    ModelError::ContextLimit(e.to_string())
                } else if e.is_instance(py, self.invalid_input.bind(py)) {
                    ModelError::Invalid(e.to_string())
                } else {
                    ModelError::Inference(e.to_string())
                }
            })
        })
    }

    pub fn embed(
        &self,
        input: Vec<ModalityPart>,
        remaining: Option<ImageAllowance>,
    ) -> Result<(Vec<f32>, ImageAllowance), ModelError> {
        self.call(|model| {
            model
                .call_method1("embed", (parts(model.py(), &input)?, remaining))?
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
                debug_assert_eq!(entry.attachments.capacity(), 0);
                let mut note = serde_json::json!(entry);
                if let Some(fields) = note.as_object_mut() {
                    fields.remove("entry_id");
                }
                list.append(("text", format!("\n{note}")))?;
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
    use tachikoma_core::{Entry, media::Attachment, models::*};

    /// Record the actual PyO3 arguments without installing torch for Rust unit tests.
    async fn recording_models() -> FullModels {
        let scheduler = Scheduler::start(
            3,
            &std::sync::Arc::new(tokio::sync::Semaphore::new(1)),
            || {
                Python::attach(|py| {
                    let code = c_str!(
                        r#"
class InvalidInput(ValueError):
    pass

class ContextLimit(InvalidInput):
    pass

class Recorder:
    InvalidInput = InvalidInput

    def __init__(self):
        self.calls = []

    def embed(self, parts, remaining):
        self.calls.append("embed-" + str(parts[0][1]))
        pixels, metadata = remaining if remaining is not None else (16, 8)
        if parts == [('image', 'image/png', b'png')]:
            if pixels < 9 or metadata < 5:
                raise self.InvalidInput("image budget")
            pixels -= 9
            metadata -= 5
        if parts == [('text', 'title: none | text: unknown')]:
            raise self.InvalidInput("bad document")
        if parts[0][1].endswith("backend index"):
            raise IndexError("invalid backend state")
        i = [
            [('text', 'task: search result | query: chart')],
            [('text', 'title: none | text: chart')],
            [('text', 'title: Graph | text: chart')],
            [('text', 'chart'), ('image', 'image/png', b'png')],
            [('image', 'image/png', b'png')],
        ].index(parts)
        return [0.] * i + [1.] + [0.] * (767-i), (pixels, metadata)

    def rerank(self, query, candidates):
        self.calls.append("rerank")
        assert query == 'chart' and candidates == ['graph', 'tag']
        return [0.1, 0.8]

    def generate(self, parts, summary):
        import json
        image = ('image', 'image/png', b'png')
        if summary:
            assert parts[-1] == image and json.loads(parts[1][1])['content'] == 'chart'
            assert all('entry_id' not in text for kind, text, *_ in parts if kind == 'text')
            for index, i in enumerate(range(1, len(parts), 3)):
                kind, text = parts[i]
                assert kind == 'text' and 'blob:sha256:' not in text
                assert not {'attachments', 'uri', 'mime_type', 'bytes'}.intersection(json.loads(text))
                jpeg = ('image', 'image/jpeg', f'jpeg-{index:02}'.encode())
                assert parts[i + 1:i + 3] == [jpeg, image]
            return json.dumps(dict(title='T', summary_markdown='chart', tags=[]))
        assert parts == [image, ('text','hint')]
        return '{"caption_markdown":"graph","extracted_tags":["tag"]}'
"#
                    );
                    let module =
                        PyModule::from_code(py, code, c_str!("record.py"), c_str!("record"))
                            .unwrap();
                    Ok(Runtime {
                        invalid_input: module.getattr("InvalidInput").unwrap().unbind(),
                        context_limit: module.getattr("ContextLimit").unwrap().unbind(),
                        model: module
                            .getattr("Recorder")
                            .unwrap()
                            .call0()
                            .unwrap()
                            .unbind(),
                    })
                })
            },
        )
        .await
        .unwrap();
        FullModels {
            model_id: "test".into(),
            scheduler,
        }
    }

    #[test]
    fn marshals_only_selected_rgb_buffers_and_original_timing() {
        let mut frames = Vec::with_capacity(512);
        frames.extend((0..240u8).map(|i| vec![i; 192]));
        let video = ModalityPart::VideoFrames {
            width: 8,
            height: 8,
            fps: 120.,
            frames: frames.into(),
        };
        crate::full::Budget::default().media(&video).unwrap();
        Python::attach(|py| {
            let list = parts(py, &[video]).unwrap();
            let item = list.get_item(0).unwrap();
            assert_eq!(item.get_item(4).unwrap().extract::<usize>().unwrap(), 240);
            assert_eq!(
                item.get_item(5).unwrap().extract::<Vec<usize>>().unwrap(),
                [0, 120]
            );
            assert_eq!(
                item.get_item(6).unwrap().extract::<Vec<Vec<u8>>>().unwrap(),
                [vec![0; 192], vec![120; 192]]
            );
        });
    }

    fn document() -> ModalityInput {
        ModalityInput {
            title: None,
            parts: vec![ModalityPart::Text("chart".into())],
        }
    }

    // Stop polling as soon as the worker signals a reply. No sleeps or races
    // with the caller resuming and submitting the next document.
    async fn pause_at_reply<F: Future + ?Sized>(mut batch: std::pin::Pin<&mut F>) {
        use std::{
            sync::Arc,
            task::{Context, Wake, Waker},
        };
        struct Reply(tokio::sync::Notify);
        impl Wake for Reply {
            fn wake(self: Arc<Self>) {
                self.0.notify_one();
            }
        }
        let signal = Arc::new(Reply(tokio::sync::Notify::new()));
        let waker = Waker::from(signal.clone());
        // The recorder needs the GIL, so its reply cannot race this first poll.
        Python::attach(|_| {
            assert!(
                batch
                    .as_mut()
                    .poll(&mut Context::from_waker(&waker))
                    .is_pending()
            )
        });
        signal.0.notified().await;
    }

    #[tokio::test]
    async fn query_and_rerank_overtake_earlier_documents_through_the_public_api() {
        use crate::scheduler::Priority;
        use std::{
            sync::mpsc,
            task::{Context, Waker},
        };
        let models = recording_models().await;
        for source in [DocumentSource::DirectSave, DocumentSource::Consolidation] {
            let (started, ready) = tokio::sync::oneshot::channel();
            let (release, wait) = mpsc::channel();
            let mut blocked = Box::pin(models.scheduler.run(Priority::Background, move |_| {
                started.send(()).unwrap();
                wait.recv().unwrap();
                Ok(())
            }));
            let mut cx = Context::from_waker(Waker::noop());
            assert!(blocked.as_mut().poll(&mut cx).is_pending());
            ready.await.unwrap();
            let mut docs = models.embed_documents(vec![document()], source);
            let mut query = models.embed_query(document());
            let mut rank = models.rerank("chart".into(), vec!["graph".into(), "tag".into()]);
            assert!(docs.as_mut().poll(&mut cx).is_pending());
            assert!(query.as_mut().poll(&mut cx).is_pending());
            assert!(rank.as_mut().poll(&mut cx).is_pending());
            release.send(()).unwrap();
            blocked.await.unwrap();
            docs.await.unwrap();
            query.await.unwrap();
            rank.await.unwrap();
        }
        let calls = models
            .scheduler
            .run(Priority::Interactive, |runtime| {
                runtime.call(|model| model.getattr("calls")?.extract::<Vec<String>>())
            })
            .await
            .unwrap();
        assert_eq!(
            calls,
            [
                "embed-task: search result | query: chart",
                "rerank",
                "embed-title: none | text: chart"
            ]
            .repeat(2)
        );
    }

    #[tokio::test]
    async fn unexpected_python_errors_are_inference_failures() {
        let models = recording_models().await;
        for text in ["backend index", "backend value"] {
            let input = ModalityInput {
                title: None,
                parts: vec![ModalityPart::Text(text.into())],
            };
            assert!(matches!(
                models.embed_query(input).await,
                Err(ModelError::Inference(_))
            ));
        }
    }

    #[tokio::test]
    async fn paused_batches_hold_their_inputs_and_replies_until_consumed_or_cancelled() {
        let models = recording_models().await;
        let submit = || {
            models.embed_documents(
                vec![document(), document(), document()],
                DocumentSource::DirectSave,
            )
        };
        let mut paused = Vec::new();
        // Pause with one accumulated vector, one unread reply and one input.
        for _ in 0..4 {
            let mut batch = submit();
            pause_at_reply(batch.as_mut()).await;
            pause_at_reply(batch.as_mut()).await;
            paused.push(batch);
        }
        assert!(matches!(submit().await, Err(ModelError::Busy)));
        drop(paused.pop());
        assert_eq!(models.embed_query(document()).await.unwrap()[0], 1.);
        for batch in paused {
            assert_eq!(batch.await.unwrap().len(), 3);
        }
        // Failure in a later document must return the batch's reservation too.
        for _ in 0..5 {
            let bad = ModalityInput {
                title: None,
                parts: vec![ModalityPart::Text("unknown".into())],
            };
            assert!(matches!(
                models
                    .embed_documents(vec![document(), bad], DocumentSource::DirectSave)
                    .await,
                Err(ModelError::Invalid(_))
            ));
        }
        assert_eq!(submit().await.unwrap().len(), 3);
    }

    #[tokio::test]
    async fn counts_items_independently_of_buffer_capacity() {
        let models = recording_models().await;
        let mut oversized = Vec::with_capacity(32768);
        oversized.push(document());
        assert!(matches!(
            models
                .embed_documents(oversized, DocumentSource::DirectSave)
                .await,
            Err(ModelError::Invalid(_))
        ));
        let mut docs = Vec::with_capacity(64);
        let mut doc = document();
        doc.parts.reserve(100);
        docs.push(doc);
        assert_eq!(
            models
                .embed_documents(docs, DocumentSource::DirectSave)
                .await
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn image_allowance_survives_redispatch_and_resets_for_the_next_batch() {
        let models = recording_models().await;
        let document = || ModalityInput {
            title: None,
            parts: vec![ModalityPart::Image {
                mime_type: "image/png".into(),
                bytes: b"png".to_vec().into(),
            }],
        };
        // Each image fits alone. A second dispatch must see the first charge.
        let save = DocumentSource::DirectSave;
        assert!(matches!(
            models.embed_documents(vec![document(), document()], save).await,
            Err(ModelError::Invalid(message)) if message.contains("image budget")
        ));
        for _ in 0..2 {
            let result = models
                .embed_documents(vec![document()], save)
                .await
                .unwrap();
            assert_eq!(result[0][4], 1.);
        }
    }

    #[tokio::test]
    async fn model_arguments_and_results_cross_the_worker_boundary() {
        let models = recording_models().await;
        let image = ModalityPart::Image {
            mime_type: "image/png".into(),
            bytes: b"png".to_vec().into(),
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
                DocumentSource::DirectSave,
            )
            .await
            .unwrap();
        for (i, v) in docs.iter().enumerate() {
            assert_eq!(v[i + 1], 1.);
        }
        let caption = models
            .describe_media(image.clone(), Some("hint".into()), CaptionPurpose::Query)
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
        let handle = |mime, digest: &str, bytes| {
            let uri = format!("blob:sha256:{}-{}", "a".repeat(64), digest.repeat(64));
            Attachment::validated("test", mime, uri, bytes)
        };
        let entry = Entry {
            attachments: vec![handle("image/jpeg", "b", 7), handle("image/png", "c", 3)],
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
        let batch_with = |attachments| SummarizationBatch {
            namespace: "test".into(),
            session_id: "demo".into(),
            entries: vec![(entry.clone(), attachments)],
        };
        // Neither media-only argument may reach the Python generation method.
        let text = ModalityPart::Text("chart".into());
        assert!(matches!(
            models.describe_media(text.clone(), None, CaptionPurpose::Query).await,
            Err(ModelError::Invalid(message)) if message == "media required"
        ));
        assert!(matches!(
            models.summarize_blackboard(batch_with(vec![image.clone(), text])).await,
            Err(ModelError::Invalid(message)) if message == "media required"
        ));
        // Distinguish both the ordering of notes and the media within a note.
        let resolved = |index| {
            vec![
                ModalityPart::Image {
                    mime_type: "image/jpeg".into(),
                    bytes: format!("jpeg-{index:02}").into_bytes().into(),
                },
                image.clone(),
            ]
        };
        // The 32 UUIDs alone would overflow the largest allowed completion.
        for count in [8, 12, 32] {
            let mut snapshot = batch_with(resolved(0));
            for index in 1..count {
                let mut note = entry.clone();
                note.entry_id = format!("b5b16e5a-b04d-4d37-aab9-{index:012x}")
                    .parse()
                    .unwrap();
                snapshot.entries.push((note, resolved(index)));
            }
            let expected: Vec<_> = snapshot
                .entries
                .iter()
                .map(|(note, _)| note.entry_id)
                .collect();
            let memory = models.summarize_blackboard(snapshot).await.unwrap();
            assert_eq!(memory.source_entry_ids, expected);
        }
        let batch = batch_with(resolved(0));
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
