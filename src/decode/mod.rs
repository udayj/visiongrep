#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod heic_macos;
mod raw;

use std::io::{BufRead, Cursor, Read, Seek};
use std::path::Path;

use image::error::DecodingError;
use image::metadata::Orientation;
use image::{
    DynamicImage, GrayImage, ImageDecoder, ImageError, ImageFormat, ImageReader, RgbImage,
};
use jpeg_decoder::{CodingProcess, Decoder, PixelFormat};

use crate::embedding::{IMAGE_SIZE, resized_dimensions};
use crate::error::ImagePreparationError;

const MAX_IMAGE_PIXELS: u64 = 100_000_000;
const MAX_IMAGE_WORKING_BYTES: u64 = 512 * 1024 * 1024;
const MIN_JPEG_SHORT_EDGE: u32 = 2 * IMAGE_SIZE;
const RGB_CHANNELS: u64 = 3;
const PREPROCESSED_RGB_BYTES: u64 = (IMAGE_SIZE as u64).pow(2) * RGB_CHANNELS;
const INPUT_TENSOR_BYTES: u64 = PREPROCESSED_RGB_BYTES * 4;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ImageKind {
    Standard,
    Raw,
    #[cfg(target_os = "macos")]
    Heic,
}

impl ImageKind {
    pub(crate) fn from_path(path: &Path) -> Option<Self> {
        let extension = path.extension()?.to_str()?.to_ascii_lowercase();
        match extension.as_str() {
            "jpg" | "jpeg" | "png" | "webp" | "bmp" | "gif" | "tif" | "tiff" => {
                Some(Self::Standard)
            }
            "cr2" | "nef" | "arw" | "dng" | "rw2" | "pef" | "raf" | "cr3" => Some(Self::Raw),
            #[cfg(target_os = "macos")]
            "heic" | "heif" | "hif" => Some(Self::Heic),
            _ => None,
        }
    }
}

pub(crate) fn load_image(path: &Path) -> Result<DynamicImage, ImagePreparationError> {
    // Direct image queries have always been able to sniff files with arbitrary extensions.
    match ImageKind::from_path(path).unwrap_or(ImageKind::Standard) {
        ImageKind::Standard => {
            let reader = ImageReader::open(path)
                .and_then(ImageReader::with_guessed_format)
                .map_err(|source| decode_error(path, source.into()))?;
            if reader.format() == Some(ImageFormat::Jpeg) {
                return decode_jpeg(path, reader.into_inner(), None);
            }
            decode_image(path, reader, None)
        }
        ImageKind::Raw => {
            let preview = raw::read_preview(path)?;
            decode_jpeg(path, Cursor::new(preview.jpeg), preview.orientation)
        }
        #[cfg(target_os = "macos")]
        ImageKind::Heic => heic_macos::load_heic(path),
    }
}

fn jpeg_scale_denominator(width: u16, height: u16) -> u16 {
    let short_edge = width.min(height);
    [8, 4, 2]
        .into_iter()
        .find(|&denominator| u32::from(short_edge.div_ceil(denominator)) >= MIN_JPEG_SHORT_EDGE)
        .unwrap_or(1)
}

fn decode_jpeg(
    path: &Path,
    mut input: impl BufRead + Seek,
    container_orientation: Option<Orientation>,
) -> Result<DynamicImage, ImagePreparationError> {
    if let Some(image) = try_decode_reduced_jpeg(path, &mut input, container_orientation)? {
        return Ok(image);
    }

    input
        .rewind()
        .map_err(|source| decode_error(path, source.into()))?;
    let reader = ImageReader::with_format(input, ImageFormat::Jpeg);
    decode_image(path, reader, container_orientation)
}

fn try_decode_reduced_jpeg(
    path: &Path,
    input: impl Read,
    container_orientation: Option<Orientation>,
) -> Result<Option<DynamicImage>, ImagePreparationError> {
    let invalid_jpeg = || {
        let source = DecodingError::from_format_hint(ImageFormat::Jpeg.into());
        decode_error(path, ImageError::Decoding(source))
    };
    let mut decoder = Decoder::new(input);
    // The full decoder accepts some JPEGs that the reduced decoder rejects.
    if decoder.read_info().is_err() {
        return Ok(None);
    }
    let info = decoder.info().ok_or_else(invalid_jpeg)?;
    let width = u32::from(info.width);
    let height = u32::from(info.height);
    let pixel_bytes = info.pixel_format.pixel_bytes() as u64;
    let decoded_bytes = u64::from(width) * u64::from(height) * pixel_bytes;
    check_dimensions(path, width, height, decoded_bytes)?;

    let denominator = jpeg_scale_denominator(info.width, info.height);
    // Lossless JPEG has no DCT blocks to scale.
    if denominator == 1
        || !matches!(info.pixel_format, PixelFormat::RGB24 | PixelFormat::L8)
        || info.coding_process == CodingProcess::Lossless
    {
        return Ok(None);
    }

    let Ok((width, height)) = decoder.scale(
        info.width.div_ceil(denominator),
        info.height.div_ceil(denominator),
    ) else {
        return Ok(None);
    };
    let (width, height) = (u32::from(width), u32::from(height));
    let decoded_bytes = u64::from(width) * u64::from(height) * pixel_bytes;
    check_working_size(path, width, height, decoded_bytes)?;

    let Ok(pixels) = decoder.decode() else {
        return Ok(None);
    };
    let rgb = if info.pixel_format == PixelFormat::L8 {
        let grayscale = GrayImage::from_raw(width, height, pixels).ok_or_else(invalid_jpeg)?;
        DynamicImage::ImageLuma8(grayscale).into_rgb8()
    } else {
        RgbImage::from_raw(width, height, pixels).ok_or_else(invalid_jpeg)?
    };
    let mut image = DynamicImage::ImageRgb8(rgb);
    let orientation = decoder
        .exif_data()
        .and_then(Orientation::from_exif_chunk)
        .or(container_orientation)
        .unwrap_or(Orientation::NoTransforms);
    image.apply_orientation(orientation);
    Ok(Some(image))
}

/// Inspects dimensions and working memory requirements before decoding pixels.
fn decode_image(
    path: &Path,
    reader: ImageReader<impl BufRead + Seek>,
    container_orientation: Option<Orientation>,
) -> Result<DynamicImage, ImagePreparationError> {
    let mut decoder = reader
        .into_decoder()
        .map_err(|source| decode_error(path, source))?;
    let (width, height) = decoder.dimensions();
    let decoded_bytes = decoder.total_bytes();
    check_working_size(path, width, height, decoded_bytes)?;

    let orientation = match container_orientation {
        Some(fallback) => decoder
            .exif_metadata()
            .map_err(|source| decode_error(path, source))?
            .as_deref()
            .and_then(Orientation::from_exif_chunk)
            .unwrap_or(fallback),
        None => decoder
            .orientation()
            .map_err(|source| decode_error(path, source))?,
    };
    let mut image =
        DynamicImage::from_decoder(decoder).map_err(|source| decode_error(path, source))?;
    image.apply_orientation(orientation);
    Ok(image)
}

fn check_working_size(
    path: &Path,
    width: u32,
    height: u32,
    decoded_bytes: u64,
) -> Result<(), ImagePreparationError> {
    let pixel_count = check_dimensions(path, width, height, decoded_bytes)?;
    let estimated_working_bytes = estimate_working_bytes(width, height, decoded_bytes, pixel_count);
    if estimated_working_bytes > MAX_IMAGE_WORKING_BYTES {
        return Err(ImagePreparationError::TooLarge {
            path: path.to_owned(),
            width,
            height,
            decoded_bytes,
            estimated_working_bytes,
        });
    }

    Ok(())
}

fn decode_error(path: &Path, source: ImageError) -> ImagePreparationError {
    ImagePreparationError::Decode {
        path: path.to_owned(),
        source,
    }
}

fn check_dimensions(
    path: &Path,
    width: u32,
    height: u32,
    decoded_bytes: u64,
) -> Result<u64, ImagePreparationError> {
    if width == 0 || height == 0 {
        return Err(ImagePreparationError::InvalidDimensions {
            path: path.to_owned(),
            width,
            height,
        });
    }
    let pixel_count = u64::from(width) * u64::from(height);
    if pixel_count > MAX_IMAGE_PIXELS {
        return Err(ImagePreparationError::TooLarge {
            path: path.to_owned(),
            width,
            height,
            decoded_bytes,
            estimated_working_bytes: estimate_working_bytes(
                width,
                height,
                decoded_bytes,
                pixel_count,
            ),
        });
    }
    Ok(pixel_count)
}

fn estimate_working_bytes(width: u32, height: u32, decoded_bytes: u64, pixel_count: u64) -> u64 {
    let (resized_width, resized_height) = resized_dimensions(width, height);
    let resized_bytes = u64::from(resized_width)
        .saturating_mul(u64::from(resized_height))
        .saturating_mul(RGB_CHANNELS);
    // Orientation can temporarily duplicate the decoded image, while conversion may allocate RGB.
    decoded_bytes
        .saturating_mul(2)
        .saturating_add(pixel_count.saturating_mul(RGB_CHANNELS))
        .saturating_add(resized_bytes)
        .saturating_add(PREPROCESSED_RGB_BYTES)
        .saturating_add(INPUT_TENSOR_BYTES)
}

#[cfg(test)]
mod tests {
    use image::codecs::gif::GifEncoder;
    use image::codecs::jpeg::JpegEncoder;
    use image::{
        ExtendedColorType, Frame, GenericImageView, ImageEncoder, Luma, Rgb, Rgba, RgbaImage,
    };

    use crate::embedding::prepare_image;

    use super::*;

    #[test]
    fn jpeg_scale_keeps_at_least_512_pixels_on_the_short_edge() {
        for (short, denominator) in [
            (511, 1),
            (1022, 1),
            (1023, 2),
            (1024, 2),
            (2044, 2),
            (2047, 4),
            (2048, 4),
            (4088, 4),
            (4095, 8),
            (4096, 8),
            (8000, 8),
        ] {
            assert_eq!(jpeg_scale_denominator(9000, short), denominator);
            assert_eq!(jpeg_scale_denominator(short, 9000), denominator);
        }
    }

    #[test]
    fn large_jpeg_decodes_at_reduced_size_and_keeps_preprocessed_tensor_close() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large.jpg");
        save_jpeg_gradient(&path, 3001, 2047);
        assert_eq!(load_image(&path).unwrap().dimensions(), (751, 512));

        let full = decode_image(&path, ImageReader::open(&path).unwrap(), None).unwrap();
        // Keep the full-decode pixels intact when feeding them to the normal preprocessing path.
        let full_path = dir.path().join("full.png");
        full.save(&full_path).unwrap();
        let full = prepare_image(&full_path, false).unwrap().values;
        let reduced = prepare_image(&path, false).unwrap().values;
        assert_eq!(reduced.len(), 3 * 256 * 256);
        assert_eq!(reduced.len(), full.len());
        let mean_difference = reduced
            .iter()
            .zip(&full)
            .map(|(a, b)| f64::from((a - b).abs()))
            .sum::<f64>()
            / f64::from(u32::try_from(full.len()).unwrap());
        // 0.012 normalized units is less than one RGB code value on average.
        assert!(
            mean_difference < 0.012,
            "mean tensor difference: {mean_difference}"
        );
    }

    #[test]
    fn small_jpeg_matches_full_decode() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("small.jpg");
        save_jpeg_gradient(&path, 800, 600);
        let full = decode_image(&path, ImageReader::open(&path).unwrap(), None).unwrap();
        assert_eq!(load_image(&path).unwrap(), full);
    }

    #[test]
    fn truncated_large_jpeg_falls_back_to_full_decode() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("truncated.jpg");
        save_jpeg_gradient(&path, 3000, 2000);
        let mut jpeg = std::fs::read(&path).unwrap();
        jpeg.truncate(jpeg.len() * 4 / 5);
        std::fs::write(&path, jpeg).unwrap();

        assert_eq!(load_image(&path).unwrap().dimensions(), (3000, 2000));
    }

    fn save_jpeg_gradient(path: &Path, width: u32, height: u32) {
        RgbImage::from_fn(width, height, |x, y| {
            let red = (255 * x / width) as u8;
            let green = (255 * y / height) as u8;
            let blue = u16::midpoint(u16::from(red), u16::from(green)) as u8;
            Rgb([red, green, blue])
        })
        .save(path)
        .unwrap();
    }

    #[test]
    fn reduced_grayscale_jpeg_orientation_prefers_exif_over_container() {
        let gray = GrayImage::from_fn(1401, 1023, |x, y| Luma([((x + y) / 10) as u8]));
        let encode = |exif: Option<&[u8]>| {
            let mut jpeg = Vec::new();
            let mut encoder = JpegEncoder::new(&mut jpeg);
            if let Some(exif) = exif {
                encoder.set_exif_metadata(exif.to_vec()).unwrap();
            }
            encoder
                .encode(
                    gray.as_raw(),
                    gray.width(),
                    gray.height(),
                    ExtendedColorType::L8,
                )
                .unwrap();
            jpeg
        };
        let path = Path::new("preview.jpg");
        let untagged = encode(None);
        let original = decode_jpeg(path, Cursor::new(&untagged), None).unwrap();
        assert_eq!(original.dimensions(), (701, 512));
        assert_eq!(original.color(), image::ColorType::Rgb8);
        let rotated = original.rotate90();
        let fallback = decode_jpeg(path, Cursor::new(&untagged), Some(Orientation::Rotate90));
        assert_eq!(fallback.unwrap(), rotated);

        // Big-endian TIFF header and one IFD entry for orientation 6 (rotate 90°).
        let exif = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";
        let tagged = decode_jpeg(
            path,
            Cursor::new(encode(Some(exif))),
            Some(Orientation::Rotate180),
        );
        assert_eq!(tagged.unwrap(), rotated);
    }

    #[test]
    fn classifies_extensions_case_insensitively() {
        for extension in ["JpEg", "PNG", "WeBP", "BMP", "GIF", "TiF", "TiFF"] {
            assert_eq!(
                ImageKind::from_path(Path::new(&format!("photo.{extension}"))),
                Some(ImageKind::Standard)
            );
        }
        for extension in ["CR2", "NEF", "ARW", "DNG", "RW2", "PEF", "RAF", "CR3"] {
            assert_eq!(
                ImageKind::from_path(Path::new(&format!("photo.{extension}"))),
                Some(ImageKind::Raw)
            );
        }
        for path in ["photo", "photo.txt", "photo.orf"] {
            assert_eq!(ImageKind::from_path(Path::new(path)), None);
        }
        for path in ["photo.HEIC", "photo.HeIf", "photo.HIF"] {
            let kind = ImageKind::from_path(Path::new(path));
            #[cfg(target_os = "macos")]
            assert_eq!(kind, Some(ImageKind::Heic));
            #[cfg(not(target_os = "macos"))]
            assert_eq!(kind, None);
        }
    }

    #[test]
    fn gif_decodes_only_the_first_frame() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("animated.gif");
        let mut encoder = GifEncoder::new(std::fs::File::create(&path).unwrap());
        for color in [Rgba([255, 0, 0, 255]), Rgba([0, 255, 0, 255])] {
            let frame = Frame::new(RgbaImage::from_pixel(8, 6, color));
            encoder.encode_frame(frame).unwrap();
        }
        drop(encoder);

        let image = load_image(&path).unwrap().into_rgb8();
        assert_eq!(image.dimensions(), (8, 6));
        assert!(image.pixels().all(|pixel| pixel.0 == [255, 0, 0]));
    }

    #[test]
    fn working_memory_estimate_includes_secondary_buffers() {
        let path = Path::new("large.png");
        let decoded_bytes = MAX_IMAGE_PIXELS * RGB_CHANNELS;
        assert!(matches!(
            check_working_size(path, 10_000, 10_000, decoded_bytes),
            Err(ImagePreparationError::TooLarge { .. })
        ));
    }
}
