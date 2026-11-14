//! A cache for decoded image data that outlives a single render.
//!
//! Applications that render the same document many times (viewers that zoom
//! and pan) can keep one [`ImageCache`] per document and pass it via
//! [`ImageDecodeParams::cache`](crate::object::stream::ImageDecodeParams::cache).
//! Large JPEGs then keep their decoded restart intervals, so only new parts
//! of an image have to be decoded, and JPEGs without restart markers are
//! transcoded only once.

use core::fmt;

#[cfg(feature = "std")]
use crate::sync::{Arc, FxHashMap, Mutex};
#[cfg(feature = "std")]
use alloc::vec::Vec;

/// A cache for decoded image data, bounded by a memory budget.
///
/// Cloning is cheap and yields a handle to the same cache.
#[derive(Clone)]
pub struct ImageCache {
    #[cfg(feature = "std")]
    inner: Arc<Mutex<Inner>>,
}

impl ImageCache {
    /// Create a cache that keeps at most about `budget_bytes` of data.
    #[cfg_attr(not(feature = "std"), allow(unused_variables))]
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            #[cfg(feature = "std")]
            inner: Arc::new(Mutex::new(Inner {
                budget: budget_bytes,
                ..Default::default()
            })),
        }
    }

    /// The number of bytes currently held.
    pub fn usage(&self) -> usize {
        #[cfg(feature = "std")]
        {
            self.inner.lock().map_or(0, |i| i.bytes)
        }
        #[cfg(not(feature = "std"))]
        {
            0
        }
    }
}

impl PartialEq for ImageCache {
    fn eq(&self, _other: &Self) -> bool {
        #[cfg(feature = "std")]
        {
            Arc::ptr_eq(&self.inner, &_other.inner)
        }
        #[cfg(not(feature = "std"))]
        {
            true
        }
    }
}

impl fmt::Debug for ImageCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ImageCache {{ {} bytes }}", self.usage())
    }
}

/// Key of a cached strip: image, scale denominator, restart interval.
#[cfg(feature = "std")]
pub(crate) type StripKey = (u64, u32, u32);

#[cfg(feature = "std")]
#[derive(Default)]
struct Inner {
    budget: usize,
    bytes: usize,
    clock: u64,
    strips: FxHashMap<StripKey, (Arc<Vec<u8>>, u64)>,
    /// Transcoded JPEGs (with restart markers); an empty vector marks a
    /// failed attempt.
    transcoded: FxHashMap<u64, (Arc<Vec<u8>>, u64)>,
}

#[cfg(feature = "std")]
impl Inner {
    fn evict(&mut self) {
        if self.bytes <= self.budget {
            return;
        }
        // Down to 90 % in one go, least recently used first.
        let target = self.budget / 10 * 9;
        let mut entries: Vec<(u64, bool, u64, u32, u32)> = self
            .strips
            .iter()
            .map(|(k, (_, used))| (*used, true, k.0, k.1, k.2))
            .chain(
                self.transcoded
                    .iter()
                    .map(|(k, (_, used))| (*used, false, *k, 0, 0)),
            )
            .collect();
        entries.sort_unstable();
        for (_, strip, a, b, c) in entries {
            if self.bytes <= target {
                break;
            }
            let removed = if strip {
                self.strips.remove(&(a, b, c)).map(|e| e.0.len())
            } else {
                self.transcoded.remove(&a).map(|e| e.0.len())
            };
            self.bytes -= removed.unwrap_or(0);
        }
    }
}

#[cfg(feature = "std")]
impl ImageCache {
    pub(crate) fn strip(&self, key: StripKey) -> Option<Arc<Vec<u8>>> {
        let mut inner = self.inner.lock().ok()?;
        inner.clock += 1;
        let clock = inner.clock;
        inner.strips.get_mut(&key).map(|e| {
            e.1 = clock;
            e.0.clone()
        })
    }

    pub(crate) fn put_strips(&self, strips: Vec<(StripKey, Vec<u8>)>) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        for (key, data) in strips {
            inner.clock += 1;
            let clock = inner.clock;
            inner.bytes += data.len();
            if let Some(old) = inner.strips.insert(key, (Arc::new(data), clock)) {
                inner.bytes -= old.0.len();
            }
        }
        inner.evict();
    }

    pub(crate) fn transcoded(&self, key: u64) -> Option<Arc<Vec<u8>>> {
        let mut inner = self.inner.lock().ok()?;
        inner.clock += 1;
        let clock = inner.clock;
        inner.transcoded.get_mut(&key).map(|e| {
            e.1 = clock;
            e.0.clone()
        })
    }

    pub(crate) fn put_transcoded(&self, key: u64, data: Arc<Vec<u8>>) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        inner.clock += 1;
        let clock = inner.clock;
        inner.bytes += data.len();
        if let Some(old) = inner.transcoded.insert(key, (data, clock)) {
            inner.bytes -= old.0.len();
        }
        inner.evict();
    }
}

/// A cheap identity for encoded image data: length plus a sample of the bytes
/// (the first 4 KiB and every 4093rd byte), hashed with FNV-1a.
#[cfg(feature = "std")]
pub(crate) fn image_key(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |b: u8| {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    for b in (data.len() as u64).to_le_bytes() {
        feed(b);
    }
    for &b in data.iter().take(4096) {
        feed(b);
    }
    for &b in data.iter().skip(4096).step_by(4093) {
        feed(b);
    }
    for &b in data.iter().rev().take(64) {
        feed(b);
    }
    h
}
