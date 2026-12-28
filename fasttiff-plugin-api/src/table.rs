//! A table of results: named, typed columns of equal length.
//!
//! What a measurement produces — a row per region, per plane — and what any
//! tool that counts or measures hands back for the user to read, sort and
//! save. Columns rather than rows, because that is how such a table is made
//! (a column of means, a column of areas) and how it crosses to the host: one
//! slice per column, not a call per cell.
//!
//! A plugin hands one back as [`Outcome::Table`](crate::Outcome::Table), and
//! the host shows it in a window of its own. [`Table::write_csv`] writes it as
//! CSV (RFC 4180), the format every spreadsheet and analysis environment
//! reads; the host's Save CSV writes exactly that.

use std::io::{self, Write};

/// A column's values: all of one type.
#[derive(Clone, Debug, PartialEq)]
pub enum ColumnData {
    F64(Vec<f64>),
    I64(Vec<i64>),
    Str(Vec<String>),
}

impl ColumnData {
    pub fn len(&self) -> usize {
        match self {
            ColumnData::F64(v) => v.len(),
            ColumnData::I64(v) => v.len(),
            ColumnData::Str(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// One column: what it is called, what its numbers are in, and its values.
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    pub name: String,
    /// What the values are in, e.g. `"micron^2"`; empty for a plain number or
    /// a label.
    pub unit: String,
    pub data: ColumnData,
}

impl Column {
    pub fn new(name: impl Into<String>, data: ColumnData) -> Column {
        Column {
            name: name.into(),
            unit: String::new(),
            data,
        }
    }

    pub fn f64(name: impl Into<String>, values: Vec<f64>) -> Column {
        Column::new(name, ColumnData::F64(values))
    }

    pub fn i64(name: impl Into<String>, values: Vec<i64>) -> Column {
        Column::new(name, ColumnData::I64(values))
    }

    pub fn str(name: impl Into<String>, values: Vec<String>) -> Column {
        Column::new(name, ColumnData::Str(values))
    }

    pub fn unit(mut self, unit: impl Into<String>) -> Column {
        self.unit = unit.into();
        self
    }
}

/// A table: a title and columns of one length each.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Table {
    /// What to call it: the window's title, a saved file's name.
    pub title: String,
    pub columns: Vec<Column>,
}

impl Table {
    pub fn new(title: impl Into<String>) -> Table {
        Table {
            title: title.into(),
            columns: Vec::new(),
        }
    }

    pub fn column(mut self, column: Column) -> Table {
        self.columns.push(column);
        self
    }

    /// Rows: the length of the first column, which [`validate`](Self::validate)
    /// says every other one matches.
    pub fn rows(&self) -> usize {
        self.columns.first().map_or(0, |c| c.data.len())
    }

    /// Whether every column is as long as the first. A ragged table has no
    /// meaning — which value is in which row? — so it is refused rather than
    /// padded.
    pub fn validate(&self) -> Result<(), String> {
        let rows = self.rows();
        match self.columns.iter().find(|c| c.data.len() != rows) {
            Some(c) => Err(format!(
                "column \"{}\" has {} values where the table has {rows} rows",
                c.name,
                c.data.len()
            )),
            None => Ok(()),
        }
    }

    /// The table as CSV: a header row of the column names, then one line per
    /// row, each ended by CRLF, with a field quoted when it holds a comma, a
    /// quote or a line break (RFC 4180). An empty text field is written as
    /// `""`, so a row of one empty label is a line readers keep rather than a
    /// blank one they skip.
    ///
    /// The header holds the names alone, as ImageJ writes its Results, so a
    /// file from here reads into anything that reads one of those; the units
    /// stay with the table. A float is written in the shortest form that
    /// reads back as the same number — in an exponent form only far from 1 —
    /// and NaN and the infinities as `NaN`, `Infinity` and `-Infinity`.
    ///
    /// Written through a buffer of its own, so `out` may be a bare file.
    /// A ragged table is refused with [`io::ErrorKind::InvalidInput`] before
    /// anything is written.
    pub fn write_csv<W: Write>(&self, out: W) -> io::Result<()> {
        self.validate()
            .map_err(|why| io::Error::new(io::ErrorKind::InvalidInput, why))?;
        if self.columns.is_empty() {
            return Ok(());
        }
        let mut out = io::BufWriter::new(out);
        for (i, c) in self.columns.iter().enumerate() {
            if i > 0 {
                out.write_all(b",")?;
            }
            write_text(&mut out, &c.name)?;
        }
        out.write_all(b"\r\n")?;
        for row in 0..self.rows() {
            for (i, c) in self.columns.iter().enumerate() {
                if i > 0 {
                    out.write_all(b",")?;
                }
                match &c.data {
                    ColumnData::F64(v) => write_f64(&mut out, v[row])?,
                    ColumnData::I64(v) => write!(out, "{}", v[row])?,
                    ColumnData::Str(v) => write_text(&mut out, &v[row])?,
                }
            }
            out.write_all(b"\r\n")?;
        }
        out.flush()
    }

    /// [`write_csv`](Self::write_csv) into a string.
    pub fn to_csv(&self) -> Result<String, String> {
        let mut bytes = Vec::new();
        self.write_csv(&mut bytes).map_err(|e| e.to_string())?;
        // Every byte written came from a `str` or a formatted number.
        String::from_utf8(bytes).map_err(|e| e.to_string())
    }
}

fn write_text<W: Write>(out: &mut W, s: &str) -> io::Result<()> {
    if s.is_empty() || s.contains([',', '"', '\r', '\n']) {
        out.write_all(b"\"")?;
        out.write_all(s.replace('"', "\"\"").as_bytes())?;
        out.write_all(b"\"")
    } else {
        out.write_all(s.as_bytes())
    }
}

/// A number as [`Table::write_csv`] writes it: Rust's shortest digits that
/// read back as the same number, positional between 1e-5 and 1e16, where that
/// stays short, and with an exponent outside, where `1e300` would otherwise
/// be three hundred digits; NaN and the infinities as `NaN`, `Infinity` and
/// `-Infinity`.
///
/// For a host that shows a table's numbers and wants to say what the saved
/// file will hold: `CsvF64(0.1 + 0.2).to_string()` is `"0.30000000000000004"`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CsvF64(pub f64);

impl std::fmt::Display for CsvF64 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v = self.0;
        match csv_form(v) {
            CsvForm::Word(w) => f.write_str(w),
            CsvForm::Positional => write!(f, "{v}"),
            CsvForm::Exponent => write!(f, "{v:e}"),
        }
    }
}

/// How [`CsvF64`] writes a number; shared with [`write_f64`], which writes
/// straight to the file rather than through a second formatter a value.
enum CsvForm {
    Word(&'static str),
    Positional,
    Exponent,
}

fn csv_form(v: f64) -> CsvForm {
    let a = v.abs();
    if v.is_nan() {
        CsvForm::Word("NaN")
    } else if v.is_infinite() {
        CsvForm::Word(if v > 0.0 { "Infinity" } else { "-Infinity" })
    } else if a == 0.0 || (1e-5..1e16).contains(&a) {
        CsvForm::Positional
    } else {
        CsvForm::Exponent
    }
}

fn write_f64<W: Write>(out: &mut W, v: f64) -> io::Result<()> {
    match csv_form(v) {
        CsvForm::Word(w) => out.write_all(w.as_bytes()),
        CsvForm::Positional => write!(out, "{v}"),
        CsvForm::Exponent => write!(out, "{v:e}"),
    }
}

#[cfg(test)]
#[path = "table_tests.rs"]
mod tests;
