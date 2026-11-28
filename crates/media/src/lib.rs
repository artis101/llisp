//! Hardware media: decoding video, and encoding and decoding JPEG, on the
//! device's own accelerators. Edge hardware has them and they should be
//! used, but which ones is a fact about the platform. It has nothing to do
//! with the shell, and nothing to do with any one channel.
//!
//! So it sits behind one trait. Whatever handles frames is given a
//! [`Media`] and never names a device itself. No backend does any work yet;
//! each one names the device it will hold, so a capability built on it
//! declares the right effect for the platform it runs on.

use std::fmt;

use llisp_core::Effect;

/// One decoded frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaError {
    /// The backend for this platform is not built yet.
    NotBuilt(&'static str),
    Failed(String),
}

impl fmt::Display for MediaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MediaError::NotBuilt(backend) => {
                write!(f, "the {backend} media backend is not built yet")
            }
            MediaError::Failed(why) => write!(f, "media failed: {why}"),
        }
    }
}

impl std::error::Error for MediaError {}

pub trait Media {
    fn name(&self) -> &'static str;

    /// The device this backend holds, as the effect a capability declares.
    fn device(&self) -> Effect;

    /// Decode one frame from an encoded video stream.
    fn decode_frame(&mut self, encoded: &[u8]) -> Result<Frame, MediaError>;

    fn decode_jpeg(&mut self, jpeg: &[u8]) -> Result<Frame, MediaError>;

    fn encode_jpeg(&mut self, frame: &Frame) -> Result<Vec<u8>, MediaError>;
}

macro_rules! unbuilt_backend {
    ($(#[$doc:meta])* $type:ident, $name:literal, $device:literal) => {
        $(#[$doc])*
        pub struct $type;

        impl Media for $type {
            fn name(&self) -> &'static str {
                $name
            }

            fn device(&self) -> Effect {
                Effect::Device($device.to_string())
            }

            fn decode_frame(&mut self, _: &[u8]) -> Result<Frame, MediaError> {
                Err(MediaError::NotBuilt($name))
            }

            fn decode_jpeg(&mut self, _: &[u8]) -> Result<Frame, MediaError> {
                Err(MediaError::NotBuilt($name))
            }

            fn encode_jpeg(&mut self, _: &Frame) -> Result<Vec<u8>, MediaError> {
                Err(MediaError::NotBuilt($name))
            }
        }
    };
}

unbuilt_backend!(
    /// Jetson: NVDEC for video, NVJPG for JPEG.
    Jetson,
    "jetson",
    "nvdec"
);
unbuilt_backend!(
    /// Apple silicon: VideoToolbox for video and JPEG.
    Apple,
    "apple",
    "videotoolbox"
);

/// The backend for the platform this was built for.
pub fn for_this_platform() -> Box<dyn Media> {
    #[cfg(target_os = "macos")]
    let media = Box::new(Apple);
    #[cfg(not(target_os = "macos"))]
    let media = Box::new(Jetson);
    media
}
