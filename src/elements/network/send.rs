//! The write an async network sink makes: one whole buffer, given up on only
//! when the peer stops taking bytes.

use crate::error::{Error, Result};
use std::time::Duration;
use tokio::io::{AsyncWrite, AsyncWriteExt};

/// Write all of `data` to `stream`, adding what goes out to `bytes_written`
/// as it does. `name` is the element's, for the error.
///
/// With a `limit`, a write that moves no byte for that long is an
/// [`Error::Io`] of kind [`TimedOut`](std::io::ErrorKind::TimedOut). tokio's
/// streams have no socket send timeout, so the deadline wraps each write. It
/// must not wrap the whole buffer: that cut off a slow peer that kept
/// reading (#828).
pub(crate) async fn write_unless_stalled(
    stream: &mut (impl AsyncWrite + Unpin),
    data: &[u8],
    limit: Option<Duration>,
    name: &str,
    bytes_written: &mut u64,
) -> Result<()> {
    let mut rest = data;
    while !rest.is_empty() {
        let written = match limit {
            Some(limit) => tokio::time::timeout(limit, stream.write(rest))
                .await
                .map_err(|_| {
                    Error::Io(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        format!("{name}: the peer took nothing for {limit:?}"),
                    ))
                })??,
            None => stream.write(rest).await?,
        };
        if written == 0 {
            return Err(Error::Io(std::io::ErrorKind::WriteZero.into()));
        }
        *bytes_written += written as u64;
        rest = &rest[written..];
    }
    Ok(())
}
