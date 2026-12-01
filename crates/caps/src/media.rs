//! The media store: where pixels wait until an engine turns them into
//! tokens. A capability that produces an image puts the bytes here and hands
//! the model a [`MediaHandle`]; the model never holds the bytes or a path.

use llisp_core::{Effect, MediaHandle, MediaKind};

use crate::{Area, AreaError, State};

/// Stored media, addressed by content.
///
/// The id is `llisp_core::digest` of the bytes, so the same picture stored
/// twice is one file. That digest is FNV-1a, which is not cryptographic yet:
/// two different pictures could be made to share an id on purpose. Nothing
/// may treat an id as proof of content until the digest is replaced.
#[derive(Debug, Clone)]
pub struct MediaStore {
    area: Area,
}

impl MediaStore {
    /// The effect a capability declares to put media in the store.
    pub fn effect() -> Effect {
        Effect::Write("media".to_string())
    }

    /// `area` must be the area granted for [`MediaStore::effect`].
    pub fn new(area: Area) -> Self {
        MediaStore { area }
    }

    /// The store inside `state`, for a capability that declares
    /// [`MediaStore::effect`].
    pub fn open(state: &State) -> Result<Self, AreaError> {
        let effect = Self::effect();
        let area = state
            .grant(&effect)?
            .ok_or_else(|| AreaError::BadName(effect.to_string()))?;
        Ok(MediaStore::new(area))
    }

    /// Store `bytes` and return the handle that names them. Images are kept
    /// as `<id>.jpg`. Video has no stored form yet and is refused.
    pub fn put(&self, bytes: &[u8], kind: MediaKind) -> Result<MediaHandle, AreaError> {
        let handle = MediaHandle {
            id: llisp_core::digest(bytes),
            kind,
        };
        self.area.write(&file_name(&handle)?, bytes)?;
        Ok(handle)
    }

    /// The area the store keeps its files in, for what is kept beside
    /// them, such as how a view was made.
    pub(crate) fn area(&self) -> &Area {
        &self.area
    }

    /// The bytes a handle names. A handle's id is only ever used as a plain
    /// file name inside the store, so a forged id cannot reach outside it.
    pub fn get(&self, handle: &MediaHandle) -> Result<Vec<u8>, AreaError> {
        self.area.read_bytes(&file_name(handle)?)
    }
}

fn file_name(handle: &MediaHandle) -> Result<String, AreaError> {
    match handle.kind {
        MediaKind::Image => Ok(format!("{}.jpg", handle.id)),
        MediaKind::Video => Err(AreaError::NotAllowed("video in the media store")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(name: &str) -> (MediaStore, std::path::PathBuf) {
        let root = std::env::temp_dir().join(format!("llisp-media-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = State::open(&root).unwrap();
        (MediaStore::open(&state).unwrap(), root)
    }

    #[test]
    fn media_is_stored_by_content_and_read_back_by_handle() {
        let (store, root) = store("put");
        let bytes = [0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10];
        let handle = store.put(&bytes, MediaKind::Image).unwrap();
        assert_eq!(handle.id, llisp_core::digest(&bytes));
        assert_eq!(store.get(&handle).unwrap(), bytes);
        // The same bytes are the same file.
        assert_eq!(store.put(&bytes, MediaKind::Image).unwrap(), handle);
        let files: Vec<_> = std::fs::read_dir(root.join("media"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(files, [format!("{}.jpg", handle.id).as_str()]);
    }

    #[test]
    fn a_forged_handle_cannot_leave_the_store() {
        let (store, _) = store("forged");
        for id in ["../notes/notes", "/etc/passwd", "a/b", ""] {
            let handle = MediaHandle {
                id: id.to_string(),
                kind: MediaKind::Image,
            };
            assert!(matches!(store.get(&handle), Err(AreaError::BadName(_))));
        }
        let video = MediaHandle {
            id: "0".to_string(),
            kind: MediaKind::Video,
        };
        assert!(matches!(store.get(&video), Err(AreaError::NotAllowed(_))));
        assert!(matches!(
            store.put(b"x", MediaKind::Video),
            Err(AreaError::NotAllowed(_))
        ));
    }
}
