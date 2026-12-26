use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use image::{ImageFormat, Rgb, RgbImage, imageops};
use rayon::prelude::*;

use crate::decode::load_image;
use crate::error::VisionGrepError;
use crate::ranking::SearchResult;

pub(crate) const MAX_RESULTS: usize = 36;
const CELL: u32 = 256;
const GAP: u32 = 4;
const STEP: u32 = CELL + GAP;
const BACKGROUND: Rgb<u8> = Rgb([224; 3]);
const INK: Rgb<u8> = Rgb([16; 3]);
const SCALE: u32 = 4;

// Five bits per row, most significant pixel on the left.
const DIGITS: [[u8; 7]; 10] = [
    [14, 17, 17, 17, 17, 17, 14],
    [4, 12, 4, 4, 4, 4, 14],
    [14, 17, 1, 2, 4, 8, 31],
    [30, 1, 1, 14, 1, 1, 30],
    [2, 6, 10, 18, 31, 2, 2],
    [31, 16, 16, 30, 1, 1, 30],
    [14, 16, 16, 30, 17, 17, 14],
    [31, 1, 2, 4, 8, 8, 8],
    [14, 17, 17, 14, 17, 17, 14],
    [14, 17, 17, 15, 1, 1, 14],
];

pub(crate) fn write(results: &[SearchResult], path: &Path) -> Result<(), VisionGrepError> {
    let count = match u32::try_from(results.len()) {
        Ok(0) => return Ok(()),
        Ok(count) if results.len() <= MAX_RESULTS => count,
        _ => {
            return Err(VisionGrepError::ContactSheetTooLarge {
                path: path.to_owned(),
                count: results.len(),
            });
        }
    };
    let thumbnails = results
        .par_iter()
        .map(|result| load_image(&result.path).map(|image| image.thumbnail(CELL, CELL).into_rgb8()))
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let (columns, rows) = grid(count);
    let mut sheet = RgbImage::from_pixel(extent(columns), extent(rows), BACKGROUND);
    for (index, thumbnail) in (0..count).zip(&thumbnails) {
        let x = index % columns * STEP;
        let y = index / columns * STEP;
        imageops::replace(
            &mut sheet,
            thumbnail,
            i64::from(x + (CELL - thumbnail.width()) / 2),
            i64::from(y + (CELL - thumbnail.height()) / 2),
        );
        draw_label(&mut sheet, x, y, index + 1);
    }

    save_png(&sheet, path).map_err(|source| VisionGrepError::ContactSheetWrite {
        path: path.to_owned(),
        source,
    })
}

fn save_png(sheet: &RgbImage, path: &Path) -> image::ImageResult<()> {
    // A buffered write can fail on flush. Report that before emitting results.
    let mut output = BufWriter::new(File::create(path)?);
    sheet.write_to(&mut output, ImageFormat::Png)?;
    output.flush()?;
    Ok(())
}

fn grid(count: u32) -> (u32, u32) {
    let columns = (count - 1).isqrt() + 1;
    (columns, count.div_ceil(columns))
}

fn extent(cells: u32) -> u32 {
    cells * STEP - GAP
}

fn draw_label(sheet: &mut RgbImage, x: u32, y: u32, number: u32) {
    let width = if number < 10 { 7 } else { 13 };
    let mut label = RgbImage::from_pixel(width * SCALE, 9 * SCALE, Rgb([255; 3]));
    let mut left = SCALE;
    for digit in number.to_string().bytes() {
        let glyph = DIGITS[usize::from(digit - b'0')];
        for (row, bits) in (1..).zip(glyph) {
            for col in 0..5 {
                if bits & (16 >> col) == 0 {
                    continue;
                }
                for dy in 0..SCALE {
                    for dx in 0..SCALE {
                        label.put_pixel(left + col * SCALE + dx, row * SCALE + dy, INK);
                    }
                }
            }
        }
        left += 6 * SCALE;
    }
    imageops::replace(sheet, &label, x.into(), y.into());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_has_gaps_only_between_cells() {
        for (count, columns, rows, width, height) in [
            (1, 1, 1, 256, 256),
            (2, 2, 1, 516, 256),
            (4, 2, 2, 516, 516),
            (5, 3, 2, 776, 516),
            (16, 4, 4, 1036, 1036),
            (36, 6, 6, 1556, 1556),
        ] {
            assert_eq!(grid(count), (columns, rows));
            assert_eq!((extent(columns), extent(rows)), (width, height));
        }
    }

    #[test]
    fn every_digit_is_visible_and_labels_fit() {
        for glyph in DIGITS {
            assert!(glyph.iter().all(|&bits| bits > 0 && bits < 32));
        }
        for number in 1..=36 {
            let mut sheet = RgbImage::from_pixel(CELL + 2, CELL + 2, BACKGROUND);
            draw_label(&mut sheet, 1, 1, number);
            assert!(sheet.pixels().any(|&pixel| pixel == INK));
            for (x, y, &pixel) in sheet.enumerate_pixels() {
                if pixel != BACKGROUND {
                    assert!((1..=CELL).contains(&x) && (1..=CELL).contains(&y));
                }
            }
        }
    }

    fn result(path: &Path) -> SearchResult {
        SearchResult {
            path: path.to_owned(),
            score: 0.5,
            terms: None,
        }
    }

    #[test]
    fn png_preserves_order_and_centers_thumbnails() {
        let dir = tempfile::tempdir().unwrap();
        let red = Rgb([255, 0, 0]);
        let green = Rgb([0, 255, 0]);
        let blue = Rgb([0, 0, 255]);
        let results = [
            ("wide.png", 512, 256, red),
            ("tall.png", 256, 512, green),
            ("square.png", 256, 256, blue),
        ]
        .map(|(name, width, height, color)| {
            let path = dir.path().join(name);
            RgbImage::from_pixel(width, height, color)
                .save(&path)
                .unwrap();
            result(&path)
        });
        let path = dir.path().join("sheet.jpg");
        write(&results, &path).unwrap();
        let sheet =
            image::load_from_memory_with_format(&std::fs::read(path).unwrap(), ImageFormat::Png)
                .unwrap()
                .into_rgb8();
        assert_eq!(sheet.dimensions(), (516, 516));
        for (x, y, color) in [
            (128, 63, BACKGROUND),
            (128, 64, red),
            (128, 191, red),
            (128, 192, BACKGROUND),
            (323, 128, BACKGROUND),
            (324, 128, green),
            (451, 128, green),
            (452, 128, BACKGROUND),
            (128, 388, blue),
            (388, 388, BACKGROUND),
        ] {
            assert_eq!(*sheet.get_pixel(x, y), color);
        }
    }

    #[test]
    fn missing_image_and_unwritable_output_identify_the_failed_path() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("input.png");
        let output = dir.path().join("sheet.png");
        let results = [result(&input)];
        assert!(
            matches!(write(&results, &output), Err(VisionGrepError::ImageDecode { path, .. }) if path == input)
        );
        assert!(!output.exists());
        RgbImage::new(32, 32).save(&input).unwrap();
        assert!(
            matches!(write(&results, dir.path()), Err(VisionGrepError::ContactSheetWrite { path, .. }) if path == dir.path())
        );
    }
}
