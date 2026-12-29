mod ingest;
mod scan;
mod snapshot;
mod store;

pub(crate) use ingest::{IngestEvent, embed_images, ingest_into_index};
pub(crate) use scan::{ImageFile, SearchRoot, discover_images, listed_images};
pub(crate) use snapshot::{IndexSnapshot, ReconciliationPlan};
pub(crate) use store::{ImageIndex, IndexLocation};
