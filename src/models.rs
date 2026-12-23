//! The user's own models: how their output is laid out, and the folder that
//! holds them (`<state>/neurowatch/plugins/nw-detect/models`).
//!
//! Each added model is `<id>.onnx` with its class file `<id>.json` beside it
//! ([`crate::classes`]). It runs beside the built-in one, and only for the
//! cameras that chose one of its classes. A class of an added model has the
//! id `<model id>__<class id>`, so two models may both know a "person".
//!
//! Files are only ever added on the plugin's own computer (`nw-detect models`,
//! or NeuroWatch's desktop app through [`crate::library`]): nothing NeuroWatch
//! or its portal sends can make the plugin load one.
use crate::classes::ClassList;
use std::path::{Path, PathBuf};

/// Between an added model's id and its class's.
pub const SEPARATOR: &str = "__";
const MAX_ID: usize = 24;
const MAX_CLASS_ID: usize = 32;
/// Added models one plugin runs.
pub const MAX_MODELS: usize = 16;
/// Classes of all models together: NeuroWatch takes a manifest of 1 MiB.
pub const MAX_CLASSES: usize = 1000;

/// What the columns of a model's output mean, found from its shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// YOLOX: `[1, cells, 5 + classes]`, boxes relative to their grid cell.
    /// Takes BGR, 0–255; every other layout takes RGB, 0–1.
    Yolox,
    /// YOLOv5 and YOLOv7: `[1, 3 × cells, 5 + classes]`, boxes in pixels.
    Anchors,
    /// YOLOv8, v9, v11 and v12: `[1, 4 + classes, cells]`, boxes in pixels.
    Columns,
    /// YOLOv10, YOLO26 and exports with suppression built in:
    /// `[1, boxes, 6]`, each `x0 y0 x1 y1 score class`.
    Final,
}

impl Layout {
    /// The layout of an output of `shape` for a model whose input has `cells`
    /// grid cells and whose class file lists `classes`.
    pub fn of(shape: &[usize], cells: usize, classes: usize) -> Result<Self, String> {
        let &[1, rows, columns] = shape else {
            return Err(format!(
                "its output {shape:?} is not one of a supported detection model"
            ));
        };
        let (layout, found) = if rows == cells && columns > 5 {
            (Self::Yolox, columns - 5)
        } else if rows == 3 * cells && columns > 5 {
            (Self::Anchors, columns - 5)
        } else if columns == cells && rows > 4 {
            (Self::Columns, rows - 4)
        } else if columns == 6 {
            return Ok(Self::Final);
        } else {
            return Err(format!(
                "its output {shape:?} is not one of a supported detection model"
            ));
        };
        if found == classes {
            Ok(layout)
        } else {
            Err(format!(
                "the model has {found} classes but its class file lists {classes}"
            ))
        }
    }

    pub fn shown(self) -> &'static str {
        match self {
            Self::Yolox => "YOLOX",
            Self::Anchors => "YOLOv5",
            Self::Columns => "YOLOv8",
            Self::Final => "end-to-end YOLO",
        }
    }
}

/// `text` as an id: `a`–`z`, `0`–`9` and single `_`, at most `max` long.
fn slug(text: &str, max: usize) -> String {
    let mut id = String::new();
    for c in text.chars() {
        if c.is_ascii_alphanumeric() {
            id.push(c.to_ascii_lowercase());
        } else if !id.is_empty() && !id.ends_with('_') {
            id.push('_');
        }
    }
    id.truncate(max);
    id.trim_end_matches('_').to_owned()
}

/// Whether `id` can be an added model's (a file name in the folder).
fn valid_id(id: &str) -> bool {
    !id.is_empty() && slug(id, MAX_ID) == id
}

/// Whether `class` is one of an added model, loaded or not.
pub fn is_added(class: &str) -> bool {
    class
        .split_once(SEPARATOR)
        .is_some_and(|(model, class)| valid_id(model) && !class.is_empty())
}

/// The class names YOLO exports keep in the ONNX file's `names`: a Python
/// dictionary, `{0: 'person', 1: "driver's cab"}`, in output order.
fn exported_names(text: &str) -> Option<Vec<String>> {
    let mut names: Vec<(usize, String)> = Vec::new();
    let mut rest = text.trim().strip_prefix('{')?.trim_start();
    while !rest.starts_with('}') {
        let (index, after) = rest.split_once(':')?;
        let index = index.trim().trim_matches(['\'', '"']).parse().ok()?;
        let after = after.trim_start();
        let quote = after.chars().next().filter(|c| matches!(c, '\'' | '"'))?;
        let mut name = String::new();
        let mut chars = after.char_indices().skip(1);
        let end = loop {
            match chars.next()? {
                (_, '\\') => name.push(chars.next()?.1),
                (at, c) if c == quote => break at + 1,
                (_, c) => name.push(c),
            }
        };
        names.push((index, name));
        rest = after[end..].trim_start();
        rest = rest.strip_prefix(',').unwrap_or(rest).trim_start();
    }
    names.sort_by_key(|(index, _)| *index);
    let in_order = names
        .iter()
        .enumerate()
        .all(|(at, (index, _))| at == *index);
    (in_order && !names.is_empty()).then(|| names.into_iter().map(|(_, name)| name).collect())
}

/// A class file for a model whose class names are `names`.
fn class_file(model: &str, names: &[String]) -> String {
    let mut taken = std::collections::HashSet::new();
    let classes: Vec<_> = names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let mut id = slug(name, MAX_CLASS_ID);
            if id.is_empty() || !taken.insert(id.clone()) {
                id = format!("class_{index}");
                taken.insert(id.clone());
            }
            let mut label: String = name.trim().chars().take(64).collect();
            if label.is_empty() {
                label = format!("Class {index}");
            } else if label == label.to_lowercase() {
                let mut chars = label.chars();
                label = chars
                    .next()
                    .map(|first| first.to_uppercase().chain(chars).collect())
                    .unwrap_or_default();
                label = label.replace('_', " ");
            }
            serde_json::json!({"id": id, "label": label})
        })
        .collect();
    let file = serde_json::json!({"name": model, "classes": classes});
    serde_json::to_string_pretty(&file).unwrap_or_default()
}

/// The added models in `folder`, by id: their ONNX files.
pub fn files(folder: &Path) -> Vec<(String, PathBuf)> {
    let mut found: Vec<(String, PathBuf)> = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let id = path.file_stem()?.to_str()?.to_owned();
            if path.extension()? != "onnx" {
                return None;
            }
            if !valid_id(&id) {
                tracing::warn!(file = %path.display(),
                    "Model not loaded: name it with a-z, 0-9 and single _, at most 24 (or use `nw-detect models add`)");
                return None;
            }
            Some((id, path))
        })
        .collect();
    found.sort();
    if found.len() > MAX_MODELS {
        tracing::warn!(
            MAX_MODELS,
            "More models than the plugin runs: the last are left out"
        );
        found.truncate(MAX_MODELS);
    }
    found
}

/// Check the model at `file` and copy it into `folder`, with its class file:
/// `classes`, else the `.json` beside it, else the names in the export.
/// Returns its id and what was found.
pub fn add(
    folder: &Path,
    file: &Path,
    name: Option<&str>,
    classes: Option<&Path>,
) -> anyhow::Result<(String, crate::detector::Model)> {
    let bytes = std::fs::read(file)
        .map_err(|error| anyhow::anyhow!("cannot read {}: {error}", file.display()))?;
    let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let name = name.map_or(stem, str::trim);
    let id = slug(name, MAX_ID);
    anyhow::ensure!(
        !id.is_empty() && name.chars().count() <= 64,
        "give the model a name of 1-64 characters with letters or digits: --name NAME"
    );
    let target = folder.join(format!("{id}.onnx"));
    anyhow::ensure!(
        !target.exists(),
        "there is a model \"{id}\" already: remove it first (nw-detect models remove {id}), or give this one another --name"
    );
    anyhow::ensure!(
        files(folder).len() < MAX_MODELS,
        "there are {MAX_MODELS} models already, the most the plugin runs"
    );
    let beside = crate::classes::beside(file);
    let text = match classes.or(beside.is_file().then_some(&*beside)) {
        Some(path) => std::fs::read_to_string(path)
            .map_err(|error| anyhow::anyhow!("cannot read {}: {error}", path.display()))?,
        None => {
            let names = crate::detector::exported(&bytes, "names")?
                .and_then(|names| exported_names(&names))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "the model does not say what it detects: write a class file (see models/README.md) and give it with --classes FILE"
                    )
                })?;
            class_file(name, &names)
        }
    };
    let mut list =
        ClassList::parse(&text).map_err(|error| anyhow::anyhow!("class file: {error}"))?;
    let mut text = text;
    if list.name != name {
        // The name given wins over the class file's own.
        let mut file: serde_json::Value = serde_json::from_str(&text)?;
        file["name"] = name.into();
        text = serde_json::to_string_pretty(&file)?;
        list.name = name.to_owned();
    }
    let options = crate::engine::EngineOptions {
        device: crate::engine::Device::Cpu,
        ..Default::default()
    };
    let model = crate::detector::Model::load_with(&bytes, name.to_owned(), list, &options)?;
    // Run it once: a model that loads may still not run.
    model.detect(&vec![114; 64 * 36 * 3], 64, 36, 0.5)?;
    std::fs::create_dir_all(folder)?;
    // The model last, and whole: a daemon starting now sees all of it or none.
    std::fs::write(folder.join(format!("{id}.json")), text)?;
    let part = folder.join(format!("{id}.part"));
    std::fs::write(&part, &bytes)?;
    std::fs::rename(&part, &target)?;
    Ok((id, model))
}

/// Delete the added model `id` and its class file.
pub fn remove(folder: &Path, id: &str) -> anyhow::Result<()> {
    anyhow::ensure!(valid_id(id), "no model \"{id}\"");
    let file = folder.join(format!("{id}.onnx"));
    anyhow::ensure!(file.is_file(), "no model \"{id}\" in {}", folder.display());
    std::fs::remove_file(&file)?;
    let _ = std::fs::remove_file(crate::classes::beside(&file));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_models_layout_is_found_from_its_output() {
        let cells = 8400; // 640 × 640
        let of = |shape: &[usize], classes| Layout::of(shape, cells, classes);
        assert_eq!(of(&[1, 8400, 85], 80), Ok(Layout::Yolox));
        assert_eq!(of(&[1, 25200, 7], 2), Ok(Layout::Anchors));
        assert_eq!(of(&[1, 84, 8400], 80), Ok(Layout::Columns));
        assert_eq!(of(&[1, 300, 6], 3), Ok(Layout::Final));
        assert_eq!(of(&[1, 8400, 6], 1), Ok(Layout::Yolox), "one class");
        assert!(of(&[1, 84, 8400], 3).unwrap_err().contains("80 classes"));
        assert!(of(&[1, 1000], 1000).is_err(), "a classifier");
    }

    #[test]
    fn names_in_an_export_become_a_class_file() {
        let names =
            exported_names(r#"{0: 'person', 1: "driver's cab", 2: 'fork\'lift', 3: 'Person'}"#)
                .unwrap();
        assert_eq!(names, ["person", "driver's cab", "fork'lift", "Person"]);
        let list = ClassList::parse(&class_file("Site", &names)).unwrap();
        let found: Vec<(&str, &str)> = list.iter().map(|c| (&*c.id, &*c.label)).collect();
        assert_eq!(
            found,
            [
                ("person", "Person"),
                ("driver_s_cab", "Driver's cab"),
                ("fork_lift", "Fork'lift"),
                ("class_3", "Person")
            ]
        );
        for bad in ["", "{}", "{0: person}", "{1: 'a'}", "{0: 'a", "['a']"] {
            assert_eq!(exported_names(bad), None, "{bad}");
        }
    }

    #[test]
    fn ids_are_safe_file_names_and_never_hold_the_separator() {
        assert_eq!(slug("My Site -- v2!", MAX_ID), "my_site_v2");
        assert!(!valid_id("../etc") && !valid_id("a__b") && !valid_id(""));
        assert!(is_added("site__forklift") && !is_added("cell_phone") && !is_added("site__"));
    }

    #[test]
    fn a_model_is_added_listed_and_removed() {
        let folder = std::env::temp_dir().join(format!("nw-detect-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let nano = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/yolox_nano.onnx");
        let (id, model) = add(&folder, &nano, Some("Site model"), None).unwrap();
        assert_eq!((id.as_str(), model.classes.len()), ("site_model", 80));
        assert_eq!(
            files(&folder),
            [(id.clone(), folder.join("site_model.onnx"))]
        );
        let again = add(&folder, &nano, Some("Site model"), None).err().unwrap();
        assert!(again.to_string().contains("already"), "{again}");
        remove(&folder, &id).unwrap();
        assert!(files(&folder).is_empty());
        assert!(remove(&folder, &id).is_err());
        assert_eq!(
            std::fs::read_dir(&folder).unwrap().count(),
            0,
            "nothing left"
        );
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
