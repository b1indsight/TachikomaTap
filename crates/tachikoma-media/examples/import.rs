//! Stream an original from stdin. Use the daemon's private root and quota.
use tachikoma_media::{LocalMedia, StorageLimits};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), String> {
    let [root, namespace, mime]: [String; 3] = std::env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "usage: import ROOT NAMESPACE MIME < original")?;
    let store = LocalMedia::open(root, StorageLimits::default()).map_err(|e| e.to_string())?;
    let attachment = store
        .import(&namespace, &mime, std::io::stdin())
        .await
        .map_err(|e| format!("{e:?}"))?;
    println!("{}", attachment.uri());
    Ok(())
}
