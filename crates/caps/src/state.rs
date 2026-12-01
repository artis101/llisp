//! The shell's state on disk, handed out one area at a time.
//!
//! A capability never sees the filesystem. It is given an [`Area`]: one
//! directory, opened in the mode its declared effect allows. File names
//! inside an area are plain names, so there is no path to escape with.

use std::{
    fmt, fs,
    io::Write,
    path::{Path, PathBuf},
};

use llisp_core::Effect;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Mode {
    Read,
    Append,
    Write,
}

#[derive(Debug)]
pub enum AreaError {
    /// The name is not a plain file name.
    BadName(String),
    /// The area was not opened in a mode that allows this.
    NotAllowed(&'static str),
    Io(std::io::Error),
}

impl fmt::Display for AreaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AreaError::BadName(name) => write!(f, "not a plain file name: `{name}`"),
            AreaError::NotAllowed(what) => write!(f, "this area does not allow {what}"),
            AreaError::Io(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for AreaError {}

impl From<std::io::Error> for AreaError {
    fn from(error: std::io::Error) -> Self {
        AreaError::Io(error)
    }
}

/// One directory of shell state, in one mode.
#[derive(Debug, Clone)]
pub struct Area {
    dir: PathBuf,
    mode: Mode,
}

impl Area {
    fn file(&self, name: &str) -> Result<PathBuf, AreaError> {
        let plain = !name.is_empty()
            && !name.starts_with('.')
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'));
        if plain {
            Ok(self.dir.join(name))
        } else {
            Err(AreaError::BadName(name.to_string()))
        }
    }

    /// Read a file. An area granted for appending cannot read back.
    pub fn read(&self, name: &str) -> Result<String, AreaError> {
        let file = self.file(name)?;
        if self.mode == Mode::Append {
            return Err(AreaError::NotAllowed("read"));
        }
        Ok(fs::read_to_string(file)?)
    }

    /// Read a file that is not text, such as a stored image.
    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>, AreaError> {
        let file = self.file(name)?;
        if self.mode == Mode::Append {
            return Err(AreaError::NotAllowed("read"));
        }
        Ok(fs::read(file)?)
    }

    /// Append one line. The line cannot contain a line break, so one call
    /// cannot forge a second record.
    pub fn append_line(&self, name: &str, line: &str) -> Result<(), AreaError> {
        if self.mode < Mode::Append {
            return Err(AreaError::NotAllowed("append"));
        }
        if line.contains(['\n', '\r']) {
            return Err(AreaError::NotAllowed("a line break inside a line"));
        }
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.file(name)?)?;
        writeln!(file, "{line}")?;
        Ok(())
    }

    /// Remove a file. Removing one that is not there is not an error.
    pub fn remove(&self, name: &str) -> Result<(), AreaError> {
        if self.mode < Mode::Write {
            return Err(AreaError::NotAllowed("remove"));
        }
        match fs::remove_file(self.file(name)?) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error.into()),
            _ => Ok(()),
        }
    }

    /// The files in the area, with when each was last changed.
    pub fn list(&self) -> Result<Vec<(String, std::time::SystemTime)>, AreaError> {
        if self.mode == Mode::Append {
            return Err(AreaError::NotAllowed("list"));
        }
        let mut files = Vec::new();
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let meta = entry.metadata()?;
            if meta.is_file()
                && let Some(name) = entry.file_name().to_str()
            {
                files.push((name.to_string(), meta.modified()?));
            }
        }
        Ok(files)
    }

    pub fn write(&self, name: &str, content: &[u8]) -> Result<(), AreaError> {
        if self.mode < Mode::Write {
            return Err(AreaError::NotAllowed("write"));
        }
        Ok(fs::write(self.file(name)?, content)?)
    }
}

/// The root of the shell's state: event log, notes, evidence, media.
#[derive(Debug, Clone)]
pub struct State {
    root: PathBuf,
}

impl State {
    pub fn open(root: impl AsRef<Path>) -> Result<State, AreaError> {
        fs::create_dir_all(root.as_ref())?;
        Ok(State {
            root: root.as_ref().to_path_buf(),
        })
    }

    /// The area a declared effect grants, in the mode it grants. Effects
    /// that are not about state (`net`, `device`, `actuate`) grant none.
    pub fn grant(&self, effect: &Effect) -> Result<Option<Area>, AreaError> {
        let (name, mode) = match effect {
            Effect::Read(area) => (area, Mode::Read),
            Effect::Append(area) => (area, Mode::Append),
            Effect::Write(area) => (area, Mode::Write),
            Effect::Net { .. } | Effect::Device(_) | Effect::Actuate(_) => return Ok(None),
        };
        let plain = !name.is_empty()
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'));
        if !plain {
            return Err(AreaError::BadName(name.clone()));
        }
        let dir = self.root.join(name);
        fs::create_dir_all(&dir)?;
        Ok(Some(Area { dir, mode }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(name: &str) -> State {
        let root = std::env::temp_dir().join(format!("llisp-state-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        State::open(root).unwrap()
    }

    #[test]
    fn an_area_allows_only_what_its_effect_declared() {
        let state = state("modes");
        let append = state
            .grant(&Effect::Append("notes".into()))
            .unwrap()
            .unwrap();
        append.append_line("notes.md", "one").unwrap();
        assert!(matches!(
            append.read("notes.md"),
            Err(AreaError::NotAllowed(_))
        ));
        assert!(matches!(
            append.write("notes.md", b"gone"),
            Err(AreaError::NotAllowed(_))
        ));

        let read = state.grant(&Effect::Read("notes".into())).unwrap().unwrap();
        assert_eq!(read.read("notes.md").unwrap(), "one\n");
        assert!(matches!(
            read.append_line("notes.md", "two"),
            Err(AreaError::NotAllowed(_))
        ));
    }

    #[test]
    fn a_file_name_is_never_a_path() {
        let state = state("names");
        let area = state
            .grant(&Effect::Write("media".into()))
            .unwrap()
            .unwrap();
        for name in ["../x", "/etc/passwd", "a/b", ".hidden", ""] {
            assert!(matches!(area.read(name), Err(AreaError::BadName(_))));
        }
        assert!(state.grant(&Effect::Read("../up".into())).is_err());
    }
}
