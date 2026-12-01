//! Images: a picture the model can look closer at and mark, the way a
//! person brings a photo up to their face or circles something on it.
//!
//! Every picture is kept as it came, its original. The model is shown a
//! view of it no larger than [`VIEW_WIDTH`] by [`VIEW_HEIGHT`], which is
//! enough most of the time and cheap. A view of a larger picture carries a
//! light grid of sectors, named like a map (`B3`), each about one view's
//! worth of the original's pixels. When the view is not enough, the model
//! names a sector, or two side by side, and sees that part again with every
//! pixel the camera has there. Marks (a rectangle, a circle, an arrow, a
//! label) are drawn on a new view, so the model can show the owner what it
//! found or keep track of it.
//!
//! Beside each view the store keeps a small record of how it was made: the
//! original, the region of it, and the marks. A new view is always made
//! from the original, never from another view, so looking closer at a
//! closer look loses nothing, and marks stay sharp. A picture with no
//! record is its own original.
//!
//! The model never sees any of this. It sees pictures, and coordinates in
//! the pixels of the picture it is looking at.

use llisp_core::{CapId, CapabilitySpec, CostHint, MediaHandle, MediaKind};
use llisp_pixels::{Raster, draw::MARK, encode, jpeg};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{AreaError, CapError, CapResult, Capability, MediaStore};

/// The largest view the model is shown.
pub const VIEW_WIDTH: usize = 640;
pub const VIEW_HEIGHT: usize = 480;

/// The most sectors a side; a grid finer than this is hard to read.
const MOST_SECTORS: usize = 6;

/// How wide a mark's lines are, and how large its label, in view pixels.
const THICKNESS: f64 = 3.0;
const LABEL_SCALE: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    Rect,
    Circle,
    Arrow,
}

impl Shape {
    fn named(name: &str) -> Option<Shape> {
        match name.trim().to_ascii_lowercase().as_str() {
            "rect" | "rectangle" | "box" => Some(Shape::Rect),
            "circle" | "ellipse" | "oval" => Some(Shape::Circle),
            "arrow" => Some(Shape::Arrow),
            _ => None,
        }
    }
}

/// A mark, in the original's pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Mark {
    shape: Shape,
    from: [f64; 2],
    to: [f64; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    label: Option<String>,
}

/// How a view was made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Record {
    /// The original's id.
    of: String,
    /// The part of the original shown: x, y, width, height.
    region: [usize; 4],
    /// The view's own size.
    size: [usize; 2],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    marks: Vec<Mark>,
    /// The sectors drawn on a view of the whole of a large original:
    /// columns and rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    grid: Option<[usize; 2]>,
}

/// What a view of a picture is, once made.
#[derive(Debug)]
pub struct View {
    pub handle: MediaHandle,
    pub width: usize,
    pub height: usize,
    /// The view has every pixel the original has in that part.
    pub full_detail: bool,
    /// For a closer look: where it is, in the picture it was taken from and
    /// in the whole frame, and how much closer.
    pub shows: Option<String>,
}

/// The shell's images, in its media store.
#[derive(Debug, Clone)]
pub struct Images {
    store: MediaStore,
}

impl Images {
    pub fn new(store: MediaStore) -> Self {
        Images { store }
    }

    /// The one way a picture comes in. It is kept as it came; what comes
    /// back is what the model should be shown: the picture itself when it
    /// is small enough, otherwise a view of all of it. A picture that does
    /// not decode is kept and shown as it is.
    pub fn take(&self, bytes: &[u8]) -> Result<MediaHandle, AreaError> {
        let original = self.store.put(bytes, MediaKind::Image)?;
        let Ok(picture) = jpeg::decode(bytes) else {
            return Ok(original);
        };
        if picture.width <= VIEW_WIDTH && picture.height <= VIEW_HEIGHT {
            return Ok(original);
        }
        let region = [0, 0, picture.width, picture.height];
        let grid = Some(grid_for(picture.width, picture.height));
        Ok(self
            .render(&original.id, &picture, region, Vec::new(), grid)?
            .handle)
    }

    /// How a view was made, or, for a picture with no record, the picture
    /// as its own original.
    fn record(&self, id: &str) -> Result<(Record, Raster), CapError> {
        let read = |id: &str| -> Result<Raster, CapError> {
            let bytes = self
                .store
                .get(&MediaHandle {
                    id: id.to_string(),
                    kind: MediaKind::Image,
                })
                .map_err(|_| CapError::Invalid(format!("no picture `{id}`")))?;
            jpeg::decode(&bytes)
                .map_err(|_| CapError::Failed(format!("picture `{id}` cannot be read")))
        };
        match self.store.area().read(&format!("{id}.json")) {
            Ok(text) => {
                let record: Record = serde_json::from_str(&text)
                    .map_err(|error| CapError::Failed(format!("picture `{id}`: {error}")))?;
                let original = read(&record.of)?;
                Ok((record, original))
            }
            Err(_) => {
                let original = read(id)?;
                let record = Record {
                    of: id.to_string(),
                    region: [0, 0, original.width, original.height],
                    size: [original.width, original.height],
                    marks: Vec::new(),
                    grid: None,
                };
                Ok((record, original))
            }
        }
    }

    /// Make the view of `region` of the original, with `marks`, store it
    /// and its record.
    fn render(
        &self,
        of: &str,
        original: &Raster,
        region: [usize; 4],
        marks: Vec<Mark>,
        grid: Option<[usize; 2]>,
    ) -> Result<View, AreaError> {
        let [x, y, w, h] = region;
        let part = original
            .crop(x, y, w, h)
            .map_err(|_| AreaError::NotAllowed("a region outside the picture"))?;
        let mut view = part.fit_within(VIEW_WIDTH, VIEW_HEIGHT);
        let full_detail = (view.width, view.height) == (w, h);
        let (sx, sy) = (view.width as f64 / w as f64, view.height as f64 / h as f64);
        let to_view = |p: [f64; 2]| ((p[0] - x as f64) * sx, (p[1] - y as f64) * sy);
        // What people see has no grid: the sectors are the model's to
        // name. Marks go on both, over the grid.
        let mut plain = grid.map(|_| view.clone());
        if let Some([columns, rows]) = grid {
            let (vw, vh) = (view.width as f64, view.height as f64);
            for column in 1..columns {
                let at = (column as f64 * vw / columns as f64).round();
                view.line((at, 0.0), (at, vh), 1.0, GRID);
            }
            for row in 1..rows {
                let at = (row as f64 * vh / rows as f64).round();
                view.line((0.0, at), (vw, at), 1.0, GRID);
            }
            for row in 0..rows {
                for column in 0..columns {
                    view.label(
                        (column as f64 * vw / columns as f64).round() + 2.0,
                        (row as f64 * vh / rows as f64).round() + 2.0,
                        &sector_name(row, column),
                        1,
                        GRID,
                    );
                }
            }
        }
        for picture in std::iter::once(&mut view).chain(plain.as_mut()) {
            for mark in &marks {
                let (a, b) = (to_view(mark.from), to_view(mark.to));
                match mark.shape {
                    Shape::Rect => picture.rectangle(a, b, THICKNESS, MARK),
                    Shape::Circle => picture.ellipse(a, b, THICKNESS, MARK),
                    Shape::Arrow => picture.arrow(a, b, THICKNESS, MARK),
                }
                if let Some(label) = &mark.label {
                    let (left, top) = match mark.shape {
                        Shape::Arrow => (a.0, a.1 + THICKNESS * 2.0),
                        _ => (a.0.min(b.0), a.1.min(b.1) - (LABEL_SCALE * 10) as f64),
                    };
                    let top = if top < 0.0 {
                        a.1.max(b.1) + THICKNESS * 2.0
                    } else {
                        top
                    };
                    picture.label(left, top, label, LABEL_SCALE, MARK);
                }
            }
        }
        let bytes = encode::jpeg(&view, encode::QUALITY);
        let handle = self.store.put(&bytes, MediaKind::Image)?;
        let record = Record {
            of: of.to_string(),
            region,
            size: [view.width, view.height],
            marks,
            grid,
        };
        if let Some(plain) = &plain {
            let bytes = encode::jpeg(plain, encode::QUALITY);
            self.store
                .area()
                .write(&format!("{}{PLAIN}", handle.id), &bytes)?;
        }
        let text = serde_json::to_string(&record).expect("a record serializes");
        self.store
            .area()
            .write(&format!("{}.json", handle.id), text.as_bytes())?;
        Ok(View {
            handle,
            width: view.width,
            height: view.height,
            full_detail,
            shows: None,
        })
    }

    /// Where a region of the original lies in a view, in the view's
    /// pixels and as the model gives a box: `x 535-640, y 148-262`.
    fn where_in(record: &Record, region: [usize; 4]) -> String {
        let [rx, ry, rw, rh] = record.region;
        let [vw, vh] = record.size;
        let [x, y, w, h] = region;
        let to_x = |ox: usize| {
            ((ox as f64 - rx as f64) * vw as f64 / rw as f64)
                .round()
                .clamp(0.0, vw as f64) as i64
        };
        let to_y = |oy: usize| {
            ((oy as f64 - ry as f64) * vh as f64 / rh as f64)
                .round()
                .clamp(0.0, vh as f64) as i64
        };
        format!(
            "x {}-{}, y {}-{}",
            to_x(x),
            to_x(x + w),
            to_y(y),
            to_y(y + h)
        )
    }

    /// A point of a view, in the original's pixels.
    fn to_original(record: &Record, x: i64, y: i64) -> [f64; 2] {
        let [rx, ry, rw, rh] = record.region;
        let [vw, vh] = record.size;
        let x = x.clamp(0, vw as i64) as f64;
        let y = y.clamp(0, vh as i64) as f64;
        [
            rx as f64 + x * rw as f64 / vw as f64,
            ry as f64 + y * rh as f64 / vh as f64,
        ]
    }

    /// A closer look at one or two sectors of the view of a whole picture,
    /// named as the grid on it names them (`B3`, `B3 B4`, `A1 D4`). Each
    /// sector is a picture of its own, cut from the original with every
    /// pixel it has there.
    pub fn zoom(&self, id: &str, sectors: &str) -> Result<Vec<View>, CapError> {
        let (record, original) = self.record(id)?;
        let (width, height) = (original.width, original.height);
        if width <= VIEW_WIDTH && height <= VIEW_HEIGHT {
            return Err(CapError::Invalid(format!(
                "picture {id} already shows every pixel there is; answer from it"
            )));
        }
        if record.region != [0, 0, width, height] {
            return Err(CapError::Invalid(format!(
                "picture {id} is already a closer look; name sectors of the whole picture"
            )));
        }
        let [columns, rows] = record.grid.unwrap_or_else(|| grid_for(width, height));
        parse_sectors(sectors, columns, rows)?
            .iter()
            .map(|cells| self.closer(id, &record, &original, [columns, rows], cells))
            .collect()
    }

    /// One closer look: a sector, or two that share a side.
    fn closer(
        &self,
        id: &str,
        record: &Record,
        original: &Raster,
        [columns, rows]: [usize; 2],
        cells: &[(usize, usize)],
    ) -> Result<View, CapError> {
        let (width, height) = (original.width, original.height);
        let span = |index: usize, count: usize, side: usize| index * side / count;
        let (c0, c1) = (
            cells.iter().map(|c| c.1).min().unwrap_or(0),
            cells.iter().map(|c| c.1).max().unwrap_or(0) + 1,
        );
        let (r0, r1) = (
            cells.iter().map(|c| c.0).min().unwrap_or(0),
            cells.iter().map(|c| c.0).max().unwrap_or(0) + 1,
        );
        let (x0, x1) = (span(c0, columns, width), span(c1, columns, width));
        let (y0, y1) = (span(r0, rows, height), span(r1, rows, height));
        let region = [x0, y0, x1 - x0, y1 - y0];
        let mut view = self
            .render(&record.of, original, region, record.marks.clone(), None)
            .map_err(|error| CapError::Failed(error.to_string()))?;
        // Where the model is looking, said at once, so it knows what part of
        // the scene this is.
        let from = record.region[2] as f64 / record.size[0] as f64;
        let now = region[2] as f64 / view.width as f64;
        let names: Vec<String> = cells.iter().map(|&(r, c)| sector_name(r, c)).collect();
        view.shows = Some(format!(
            "sector{} {}: {} of picture {id}, the {} of the whole frame, {:.1} times closer",
            if names.len() > 1 { "s" } else { "" },
            names.join(" and "),
            Self::where_in(record, region),
            place(region, width, height),
            from / now
        ));
        Ok(view)
    }

    /// View `id` with one more mark, between two points of the view.
    pub fn mark(
        &self,
        id: &str,
        shape: Shape,
        corners: [i64; 4],
        label: Option<String>,
    ) -> Result<View, CapError> {
        let (record, original) = self.record(id)?;
        let [x1, y1, x2, y2] = corners;
        let [vw, vh] = record.size;
        let (cx, cy) = (
            |x: i64| x.clamp(0, vw as i64),
            |y: i64| y.clamp(0, vh as i64),
        );
        // What was drawn, said back in the picture's own pixels, kept inside
        // it: the model sees where its mark landed, not only that it did.
        let drawn = match shape {
            Shape::Arrow => format!(
                "an arrow from {},{} to {},{}",
                cx(x1),
                cy(y1),
                cx(x2),
                cy(y2)
            ),
            Shape::Rect | Shape::Circle => format!(
                "a {} around x {}-{}, y {}-{}",
                if shape == Shape::Rect {
                    "box"
                } else {
                    "circle"
                },
                cx(x1.min(x2)),
                cx(x1.max(x2)),
                cy(y1.min(y2)),
                cy(y1.max(y2))
            ),
        };
        let said = match &label {
            Some(label) => format!("{drawn}, labelled \"{label}\", on picture {id}"),
            None => format!("{drawn} on picture {id}"),
        };
        let mut marks = record.marks.clone();
        marks.push(Mark {
            shape,
            from: Self::to_original(&record, x1, y1),
            to: Self::to_original(&record, x2, y2),
            label,
        });
        let mut view = self
            .render(&record.of, &original, record.region, marks, record.grid)
            .map_err(|error| CapError::Failed(error.to_string()))?;
        view.shows = Some(said);
        Ok(view)
    }
}

/// How sectors are named in a call: one, or two with a space between.
/// Rows run A to F and columns 1 to 6, the most a grid has.
const SECTORS: &str = "^[A-F][1-6]( [A-F][1-6])?$";

/// Beside a view drawn with a grid, the same view without it, for
/// people: `<id>.plain.jpg`.
pub const PLAIN: &str = ".plain.jpg";

/// The colour of the sector grid: a light grey that reads on most scenes.
const GRID: llisp_pixels::draw::Rgb = [230, 230, 230];

/// The sectors for an original: about one view's worth of its pixels each,
/// at least two a side.
fn grid_for(width: usize, height: usize) -> [usize; 2] {
    let count = |side: usize, view: usize| {
        ((side as f64 / view as f64).round() as usize).clamp(2, MOST_SECTORS)
    };
    // Rows are counted against a 16:9 view's height, the shape of most
    // cameras, so a wide frame gets square-ish sectors.
    [count(width, VIEW_WIDTH), count(height, VIEW_WIDTH * 9 / 16)]
}

/// `A1` is the top-left sector: a letter for the row, a number for the
/// column.
fn sector_name(row: usize, column: usize) -> String {
    format!("{}{}", (b'A' + row as u8) as char, column + 1)
}

/// The sectors a call names, one or two, as the looks they make: one
/// picture each. Each sector is (row, column).
fn parse_sectors(
    text: &str,
    columns: usize,
    rows: usize,
) -> Result<Vec<Vec<(usize, usize)>>, CapError> {
    let last = sector_name(rows - 1, columns - 1);
    let range = format!("the sectors are A1 to {last}");
    let cells: Vec<(usize, usize)> = text
        .split(|c: char| c == ',' || c == '+' || c.is_whitespace())
        .filter(|word| !word.is_empty() && !word.eq_ignore_ascii_case("and"))
        .map(|word| {
            let word = word.trim().to_ascii_uppercase();
            let mut chars = word.chars();
            let row = chars
                .next()
                .filter(char::is_ascii_uppercase)
                .map(|c| (c as u8 - b'A') as usize);
            let column = chars
                .as_str()
                .parse::<usize>()
                .ok()
                .filter(|&n| n >= 1)
                .map(|n| n - 1);
            match (row, column) {
                (Some(row), Some(column)) if row < rows && column < columns => Ok((row, column)),
                _ => Err(CapError::Invalid(format!("no sector `{word}`: {range}"))),
            }
        })
        .collect::<Result<_, _>>()?;
    match cells.as_slice() {
        [_] => Ok(vec![cells]),
        [a, b] if a == b => Ok(vec![vec![*a]]),
        [a, b] => Ok(vec![vec![*a], vec![*b]]),
        [] => Err(CapError::Invalid(format!(
            "`sectors` names one sector: {range}"
        ))),
        _ => Err(CapError::Invalid(
            "one sector or two at once; not more".to_string(),
        )),
    }
}

/// Where a region's middle lies in a frame, in words: `upper right`,
/// `middle left`, `centre`.
fn place(region: [usize; 4], width: usize, height: usize) -> String {
    let [x, y, w, h] = region;
    let third = |middle: f64, side: usize| (3.0 * middle / side as f64).clamp(0.0, 2.0) as usize;
    let column = ["left", "centre", "right"][third(x as f64 + w as f64 / 2.0, width)];
    let row = ["upper", "middle", "lower"][third(y as f64 + h as f64 / 2.0, height)];
    match (row, column) {
        ("middle", "centre") => "centre".to_string(),
        ("middle", column) => format!("middle {column}"),
        (row, column) => format!("{row} {column}"),
    }
}

/// The picture a call names, by its id, as the model saw it.
fn picture(args: &Value) -> Result<String, CapError> {
    let id = args["image"].as_str().unwrap_or_default().trim();
    let id = id
        .strip_prefix("[media ")
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(id);
    if id.is_empty() {
        return Err(CapError::Invalid("`image` names a picture".to_string()));
    }
    Ok(id.to_string())
}

fn corners(args: &Value) -> Result<[i64; 4], CapError> {
    let mut out = [0i64; 4];
    for (slot, name) in out.iter_mut().zip(["x1", "y1", "x2", "y2"]) {
        *slot = args[name]
            .as_f64()
            .ok_or_else(|| CapError::Invalid(format!("`{name}` is a number of pixels")))?
            .round() as i64;
    }
    Ok(out)
}

fn result(view: View) -> CapResult {
    results(vec![view])
}

/// One picture is described as itself; several as a list, in order.
fn results(views: Vec<View>) -> CapResult {
    let mut described: Vec<Value> = views.iter().map(describe).collect();
    let value = if described.len() == 1 {
        described.remove(0)
    } else {
        json!({ "images": described })
    };
    CapResult {
        value,
        media: views.into_iter().map(|view| view.handle).collect(),
    }
}

fn describe(view: &View) -> Value {
    let mut value = json!({
        "image": view.handle.id,
        "size": format!("{}x{}", view.width, view.height),
    });
    if let Some(shows) = &view.shows {
        value["shows"] = json!(shows);
    }
    if view.full_detail {
        value["detail"] = json!("full: there is no more detail to see here");
    }
    value
}

fn corner_args(extra: Value) -> Value {
    let mut properties = json!({
        "image": { "type": "string" },
        "x1": { "type": "integer" },
        "y1": { "type": "integer" },
        "x2": { "type": "integer" },
        "y2": { "type": "integer" },
    });
    if let (Some(all), Some(more)) = (properties.as_object_mut(), extra.as_object()) {
        all.extend(more.clone());
    }
    properties
}

/// `image.zoom`: look closer at part of a picture.
pub struct ImageZoom {
    spec: CapabilitySpec,
    images: Images,
}

impl ImageZoom {
    pub fn new(images: Images) -> Self {
        ImageZoom {
            spec: CapabilitySpec {
                id: CapId::new("image.zoom", 1),
                summary: "Look closer at part of a picture. One call per question, naming at \
                          most two sectors of the grid drawn on it: a letter for the row from \
                          the top and a number for the column from the left, such as B3, B3 B4 \
                          or A1 D4. Choose the one or two that hold what you need; there is no \
                          second look. You see each with every pixel the camera has there."
                    .to_string(),
                args: json!({
                    "type": "object",
                    "properties": {
                        "image": { "type": "string" },
                        "sectors": { "type": "string", "pattern": SECTORS },
                    },
                    "required": ["image", "sectors"],
                }),
                result: json!({ "type": "object" }),
                effects: vec![MediaStore::effect()],
                cost: CostHint {
                    latency_ms: 200,
                    image_tokens: 300,
                },
            },
            images,
        }
    }
}

impl Capability for ImageZoom {
    fn spec(&self) -> &CapabilitySpec {
        &self.spec
    }

    fn call(&mut self, args: &Value) -> Result<CapResult, CapError> {
        let id = picture(args)?;
        let sectors = args["sectors"].as_str().unwrap_or_default();
        Ok(results(self.images.zoom(&id, sectors)?))
    }
}

/// `image.mark`: draw a rectangle, circle or arrow on a picture, with an
/// optional label.
pub struct ImageMark {
    spec: CapabilitySpec,
    images: Images,
}

impl ImageMark {
    pub fn new(images: Images) -> Self {
        ImageMark {
            spec: CapabilitySpec {
                id: CapId::new("image.mark", 1),
                summary: "Mark something on a picture, to show the owner or to keep track of \
                          it: `shape` is rect, circle or arrow; x1,y1 and x2,y2 are opposite \
                          corners, in pixels of the picture as you see it (an arrow points from \
                          x1,y1 to x2,y2); `label` is a few words to write beside it."
                    .to_string(),
                args: json!({
                    "type": "object",
                    "properties": corner_args(json!({
                        "shape": { "type": "string", "enum": ["rect", "circle", "arrow"] },
                        "label": { "type": "string" },
                    })),
                    "required": ["image", "shape", "x1", "y1", "x2", "y2"],
                }),
                result: json!({ "type": "object" }),
                effects: vec![MediaStore::effect()],
                cost: CostHint {
                    latency_ms: 200,
                    image_tokens: 300,
                },
            },
            images,
        }
    }
}

impl Capability for ImageMark {
    fn spec(&self) -> &CapabilitySpec {
        &self.spec
    }

    fn call(&mut self, args: &Value) -> Result<CapResult, CapError> {
        let id = picture(args)?;
        let name = args["shape"].as_str().unwrap_or_default();
        let shape = Shape::named(name).ok_or_else(|| {
            CapError::Invalid(format!("`shape` is rect, circle or arrow, not `{name}`"))
        })?;
        let label = args["label"]
            .as_str()
            .map(str::trim)
            .filter(|label| !label.is_empty())
            .map(|label| label.chars().take(40).collect());
        Ok(result(self.images.mark(
            &id,
            shape,
            corners(args)?,
            label,
        )?))
    }
}

/// The image capabilities, over the shell's media store.
pub fn capabilities(store: MediaStore) -> Vec<Box<dyn Capability>> {
    let images = Images::new(store);
    vec![
        Box::new(ImageZoom::new(images.clone())),
        Box::new(ImageMark::new(images)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::State;

    fn images(name: &str) -> (Images, std::path::PathBuf) {
        let root = std::env::temp_dir().join(format!("llisp-image-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = State::open(&root).unwrap();
        (Images::new(MediaStore::open(&state).unwrap()), root)
    }

    /// A 2560x1440 scene: grey, with a small red square at 2000,300 and a
    /// small blue one at 400,1100, each 40 pixels a side.
    fn scene() -> Vec<u8> {
        let mut picture = Raster::filled(2560, 1440, [128, 128, 128]);
        for (x0, y0, color) in [(2000, 300, [220, 20, 20]), (400, 1100, [20, 20, 220])] {
            for y in y0..y0 + 40 {
                for x in x0..x0 + 40 {
                    let at = (y * 2560 + x) * 3;
                    picture.rgb8[at..at + 3].copy_from_slice(&color);
                }
            }
        }
        encode::jpeg(&picture, 90)
    }

    fn decoded(images: &Images, handle: &MediaHandle) -> Raster {
        jpeg::decode(&images.store.get(handle).unwrap()).unwrap()
    }

    fn pixel(picture: &Raster, x: usize, y: usize) -> [u8; 3] {
        let at = (y * picture.width + x) * 3;
        [picture.rgb8[at], picture.rgb8[at + 1], picture.rgb8[at + 2]]
    }

    #[test]
    fn a_large_picture_is_kept_and_shown_as_a_small_view() {
        let (images, _) = images("take");
        let bytes = scene();
        let shown = images.take(&bytes).unwrap();
        let view = decoded(&images, &shown);
        assert_eq!((view.width, view.height), (640, 360));
        // The original is kept untouched.
        let original = MediaHandle {
            id: llisp_core::digest(&bytes),
            kind: MediaKind::Image,
        };
        assert_eq!(images.store.get(&original).unwrap(), bytes);
        // A small picture is shown as it came.
        let small = encode::jpeg(&Raster::filled(320, 200, [1, 2, 3]), 90);
        assert_eq!(images.take(&small).unwrap().id, llisp_core::digest(&small));
    }

    #[test]
    fn the_view_carries_a_grid_of_sectors_sized_to_the_camera() {
        assert_eq!(grid_for(2560, 1440), [4, 4]);
        assert_eq!(grid_for(2688, 1512), [4, 4]);
        assert_eq!(grid_for(1280, 720), [2, 2]);
        assert_eq!(grid_for(3840, 2160), [6, 6]);
        let (images, _) = images("grid");
        let shown = images.take(&scene()).unwrap();
        let view = decoded(&images, &shown);
        // The line between columns 1 and 2, a quarter of the way across.
        let line = pixel(&view, 160, 200);
        assert!(line.iter().all(|&c| c > 190), "{line:?}");
        // People see the same view without it.
        let plain = images
            .store
            .area()
            .read_bytes(&format!("{}{PLAIN}", shown.id))
            .unwrap();
        let plain = jpeg::decode(&plain).unwrap();
        assert_eq!((plain.width, plain.height), (view.width, view.height));
        let under = pixel(&plain, 160, 200);
        assert!(under.iter().any(|&c| c < 150), "{under:?}");
    }

    #[test]
    fn a_sector_is_shown_with_every_pixel_and_said_where_it_is() {
        let (images, _) = images("zoom");
        let shown = images.take(&scene()).unwrap();
        // The red square, at 2000,300 of 2560x1440, is in the top row and
        // the last of four columns: A4, 640x360 pixels of the original.
        let closer = images.zoom(&shown.id, "a4").unwrap().remove(0);
        assert!(closer.full_detail);
        assert_eq!((closer.width, closer.height), (640, 360));
        let red = pixel(&decoded(&images, &closer.handle), 100, 320);
        assert!(red[0] > 180 && red[1] < 70, "{red:?}");
        assert_eq!(
            closer.shows.as_deref(),
            Some(&*format!(
                "sector A4: x 480-640, y 0-90 of picture {}, the upper right of the whole \
                 frame, 4.0 times closer",
                shown.id
            ))
        );
        // Two side by side, or one above the other: a picture each, in the
        // order named, each with every pixel.
        for pair in ["A3 A4", "B4, A4"] {
            let looks = images.zoom(&shown.id, pair).unwrap();
            assert_eq!(looks.len(), 2, "{pair}");
            assert!(looks.iter().all(|look| look.full_detail
                && (look.width, look.height) == (640, 360)));
        }
        let below = images.zoom(&shown.id, "B4 A4").unwrap();
        assert!(below[0].shows.as_deref().unwrap().starts_with("sector B4:"));
    }

    #[test]
    fn sectors_apart_are_two_looks_and_nonsense_is_refused() {
        let (images, _) = images("sectors");
        let shown = images.take(&scene()).unwrap();
        // Two apart: each its own picture, with every pixel.
        let apart = images.zoom(&shown.id, "A3 B4").unwrap();
        assert_eq!(apart.len(), 2);
        assert!(apart.iter().all(|view| view.full_detail));
        assert!(apart[0].shows.as_deref().unwrap().starts_with("sector A3:"));
        assert!(apart[1].shows.as_deref().unwrap().starts_with("sector B4:"));
        assert_eq!(images.zoom(&shown.id, "C2 C2").unwrap().len(), 1);
        for bad in ["", "E1", "A5", "A1 A2 A3", "x9"] {
            assert!(
                matches!(images.zoom(&shown.id, bad), Err(CapError::Invalid(_))),
                "{bad}"
            );
        }
        let closer = images.zoom(&shown.id, "A1").unwrap().remove(0);
        assert!(images.zoom(&closer.handle.id, "A1").is_err());
        // A picture that is already every pixel has nothing to zoom into.
        let small = images
            .take(&encode::jpeg(&Raster::filled(640, 360, [9, 9, 9]), 90))
            .unwrap();
        assert!(images.zoom(&small.id, "A1").is_err());
    }

    #[test]
    fn a_mark_lands_where_it_was_asked_and_survives_a_closer_look() {
        let (images, _) = images("mark");
        let shown = images.take(&scene()).unwrap();
        let marked = images
            .mark(
                &shown.id,
                Shape::Rect,
                [90, 265, 120, 295],
                Some("blue".to_string()),
            )
            .unwrap();
        assert_eq!((marked.width, marked.height), (640, 360));
        assert_eq!(
            marked.shows.as_deref(),
            Some(&*format!(
                "a box around x 90-120, y 265-295, labelled \"blue\", on picture {}",
                shown.id
            ))
        );
        let picture = decoded(&images, &marked.handle);
        let edge = pixel(&picture, 90, 280);
        assert!(edge[0] > 200 && edge[2] > 100 && edge[1] < 100, "{edge:?}");
        // Looking closer keeps the mark, drawn sharp at the new scale: the
        // blue square is in D1 (0..640, 1080..1440 of the original), the
        // rectangle's left edge at 360 of it, its middle at 1120.
        let closer = images.zoom(&marked.handle.id, "D1").unwrap().remove(0);
        let picture = decoded(&images, &closer.handle);
        let edge = pixel(&picture, 360, 1120 - 1080);
        assert!(edge[0] > 200 && edge[1] < 100, "{edge:?}");
    }

    #[test]
    fn the_capabilities_take_the_id_as_the_model_sees_it_and_refuse_nonsense() {
        let (images, _) = images("caps");
        let shown = images.take(&scene()).unwrap();
        let mut caps = capabilities(images.store.clone());
        let (zoom, mark) = caps.split_at_mut(1);
        let args = json!({ "image": format!("[media {}]", shown.id), "sectors": "B2" });
        let result = zoom[0].call(&args).unwrap();
        assert_eq!(result.value["size"], "640x360");
        assert_eq!(result.media.len(), 1);
        assert!(
            zoom[0]
                .call(&json!({ "image": "nope", "sectors": "A1" }))
                .is_err()
        );
        let bad = json!({ "image": shown.id, "shape": "star", "x1": 0, "y1": 0, "x2": 9, "y2": 9 });
        assert!(mark[0].call(&bad).is_err());
    }
}
