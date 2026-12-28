//! A table written as CSV and read back with an independent RFC 4180 reader
//! must give back every value: every float bit for bit, every string byte for
//! byte.

use super::*;

/// RFC 4180, read: records end in CRLF, a quoted field may hold commas,
/// line breaks and doubled quotes.
fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let mut records = Vec::new();
    let mut record = Vec::new();
    let mut field = String::new();
    let mut chars = text.chars().peekable();
    let mut quoted = false;
    while let Some(c) = chars.next() {
        if quoted {
            match c {
                '"' if chars.peek() == Some(&'"') => {
                    chars.next();
                    field.push('"');
                }
                '"' => quoted = false,
                _ => field.push(c),
            }
            continue;
        }
        match c {
            '"' => quoted = true,
            ',' => record.push(std::mem::take(&mut field)),
            '\r' => {
                assert_eq!(chars.next(), Some('\n'), "a bare CR ends no record");
                record.push(std::mem::take(&mut field));
                records.push(std::mem::take(&mut record));
            }
            '\n' => panic!("a record ended in LF alone"),
            _ => field.push(c),
        }
    }
    assert!(
        field.is_empty() && record.is_empty(),
        "the last record is unterminated"
    );
    records
}

fn floats() -> Vec<f64> {
    vec![
        0.1,
        1.0 / 3.0,
        -0.0,
        0.0,
        1e300,
        -1e-300,
        f64::MIN_POSITIVE,
        5e-324,
        f64::MAX,
        f64::MIN,
        1e-5,
        9.999999999999999e-6,
        1e16,
        9_999_999_999_999_998.0,
        123_456_789.123_456_78,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::EPSILON,
        2.5,
    ]
}

fn table() -> Table {
    let n = floats().len();
    let texts: Vec<String> = [
        "plain",
        "comma, inside",
        "a \"quote\"",
        "line\r\nbreak",
        "",
        " spaced ",
        "ünïcode µm²",
        "lf\nonly",
        "\"",
        ",",
    ]
    .iter()
    .cycle()
    .take(n)
    .map(|s| s.to_string())
    .collect();
    let ints: Vec<i64> = [i64::MIN, i64::MAX, 0, -1, 42]
        .iter()
        .copied()
        .cycle()
        .take(n)
        .collect();
    Table::new("round trip")
        .column(Column::f64("Value", floats()).unit("micron"))
        .column(Column::i64("Count", ints))
        .column(Column::str("Label, quoted", texts))
}

#[test]
fn csv_reads_back_to_identical_values() {
    let t = table();
    let csv = t.to_csv().expect("a valid table");
    let records = parse_csv(&csv);
    assert_eq!(records.len(), t.rows() + 1);
    assert_eq!(records[0], ["Value", "Count", "Label, quoted"]);
    for (row, record) in records[1..].iter().enumerate() {
        let ColumnData::F64(f) = &t.columns[0].data else {
            unreachable!()
        };
        let back: f64 = record[0].parse().expect("a float");
        assert_eq!(
            back.to_bits(),
            f[row].to_bits(),
            "{:?} as {:?}",
            f[row],
            record[0]
        );
        let ColumnData::I64(i) = &t.columns[1].data else {
            unreachable!()
        };
        assert_eq!(record[1].parse::<i64>().expect("an integer"), i[row]);
        let ColumnData::Str(s) = &t.columns[2].data else {
            unreachable!()
        };
        assert_eq!(record[2], s[row]);
    }
}

/// The shortest digits that read back, positional near 1 and with an exponent
/// far from it, so neither a third nor `1e300` becomes a wall of digits.
#[test]
fn floats_are_written_short() {
    let t = Table::new("t").column(Column::f64(
        "v",
        vec![
            0.1,
            1.0 / 3.0,
            100.0,
            -0.0,
            1e300,
            1.5e-7,
            f64::NAN,
            f64::NEG_INFINITY,
        ],
    ));
    assert_eq!(
        t.to_csv().expect("a valid table"),
        "v\r\n0.1\r\n0.3333333333333333\r\n100\r\n-0\r\n1e300\r\n1.5e-7\r\nNaN\r\n-Infinity\r\n"
    );
}

/// `CsvF64` is what the file holds, cell for cell, so a host can show it.
#[test]
fn csv_f64_writes_what_the_csv_holds() {
    let values = floats();
    let t = Table::new("t").column(Column::f64("v", values.clone()));
    let csv = t.to_csv().expect("a valid table");
    let cells: Vec<&str> = csv
        .split("\r\n")
        .skip(1)
        .filter(|l| !l.is_empty())
        .collect();
    let shown: Vec<String> = values.iter().map(|&v| CsvF64(v).to_string()).collect();
    assert_eq!(cells, shown);
    assert_eq!(CsvF64(0.1 + 0.2).to_string(), "0.30000000000000004");
}

#[test]
fn only_fields_that_need_quotes_get_them() {
    let t = Table::new("t").column(Column::str(
        "name",
        vec!["a b".into(), "a,b".into(), "say \"hi\"".into()],
    ));
    assert_eq!(
        t.to_csv().expect("a valid table"),
        "name\r\na b\r\n\"a,b\"\r\n\"say \"\"hi\"\"\"\r\n"
    );
}

/// A row of one empty label is `""`, not a blank line: common readers
/// (pandas by default, Python's `csv` module) skip blank lines, and the row
/// with them. An empty name in the header is the same.
#[test]
fn an_empty_text_field_is_quoted_so_its_row_is_kept() {
    let t = Table::new("t").column(Column::str(
        "label",
        vec!["a".into(), String::new(), "b".into()],
    ));
    let csv = t.to_csv().expect("a valid table");
    assert_eq!(csv, "label\r\na\r\n\"\"\r\nb\r\n");
    assert_eq!(parse_csv(&csv), [["label"], ["a"], [""], ["b"]]);
    let unnamed = Table::new("t").column(Column::i64("", vec![7]));
    assert_eq!(unnamed.to_csv().expect("a valid table"), "\"\"\r\n7\r\n");
    // Several columns quote an empty field too: harmless, and one rule.
    let two = Table::new("t")
        .column(Column::str("a", vec![String::new()]))
        .column(Column::i64("b", vec![1]));
    assert_eq!(two.to_csv().expect("a valid table"), "a,b\r\n\"\",1\r\n");
}

/// A writer that counts the writes reaching it.
struct Counted {
    calls: usize,
    bytes: Vec<u8>,
}

impl Write for Counted {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.calls += 1;
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Fields go out through a buffer, not a write each, so a bare file is not a
/// system call per cell.
#[test]
fn the_csv_is_written_in_few_large_writes() {
    let n = 5000;
    let t = Table::new("t")
        .column(Column::f64("v", (0..n).map(|i| i as f64 / 7.0).collect()))
        .column(Column::i64("n", (0..n as i64).collect()))
        .column(Column::str("s", vec!["x".to_string(); n]));
    let mut out = Counted {
        calls: 0,
        bytes: Vec::new(),
    };
    t.write_csv(&mut out).expect("written");
    assert_eq!(out.bytes, t.to_csv().expect("a valid table").into_bytes());
    assert!(out.calls * 64 < n, "{} writes for {n} rows", out.calls);
}

#[test]
fn a_ragged_table_is_refused() {
    let t = Table::new("t")
        .column(Column::f64("a", vec![1.0, 2.0]))
        .column(Column::i64("b", vec![1]));
    let why = t.validate().expect_err("ragged");
    assert!(
        why.contains("\"b\"") && why.contains('1') && why.contains('2'),
        "{why}"
    );
    let mut out = Vec::new();
    let err = t.write_csv(&mut out).expect_err("ragged");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    assert!(out.is_empty(), "nothing is written before the refusal");
}

#[test]
fn an_empty_table_writes_nothing_and_a_rowless_one_its_header() {
    assert_eq!(Table::new("t").to_csv().expect("valid"), "");
    let header_only = Table::new("t")
        .column(Column::f64("a", Vec::new()))
        .column(Column::str("b", Vec::new()));
    assert_eq!(header_only.rows(), 0);
    assert_eq!(header_only.to_csv().expect("valid"), "a,b\r\n");
}

#[test]
fn a_column_knows_its_length_and_unit() {
    let c = Column::i64("n", vec![1, 2, 3]).unit("count");
    assert_eq!((c.data.len(), c.unit.as_str()), (3, "count"));
    assert!(!c.data.is_empty());
    assert!(ColumnData::Str(Vec::new()).is_empty());
}
