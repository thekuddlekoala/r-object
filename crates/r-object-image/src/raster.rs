//! PNG, JPEG, WebP, GIF, BMP and TGA through the `image` crate, decoded to RGBA8.

use std::io::Cursor;

use image::ImageDecoder;

use crate::{Container, Image, ImageError, PixelFormat, layout, pixel};

fn image_format(container: Container) -> Option<image::ImageFormat> {
	Some(match container {
		Container::Png => image::ImageFormat::Png,
		Container::Jpeg => image::ImageFormat::Jpeg,
		Container::Webp => image::ImageFormat::WebP,
		Container::Gif => image::ImageFormat::Gif,
		Container::Bmp => image::ImageFormat::Bmp,
		Container::Tga => image::ImageFormat::Tga,
		_ => return None,
	})
}

/// Texels a byte of a JPEG holds at most: every 8x8 block takes a bit or more, and with the components' sampling
/// as uneven as it can be a block covers two 8x8 squares of the image.
const JPEG_TEXELS_A_BYTE: u64 = 1024;

/// An image whose header claims a size past the limits, or a JPEG one its file can't hold (its decoder reports no
/// missing texels), is refused before its texels are allocated.
pub(crate) fn decode(bytes: &[u8], container: Container) -> Result<Image, ImageError> {
	let Some(format) = image_format(container) else {
		return Err(ImageError::Unrecognised);
	};
	let mut reader = image::ImageReader::with_format(Cursor::new(bytes), format);
	let mut limits = image::Limits::default();
	limits.max_image_width = Some(layout::MAX_DIMENSION);
	limits.max_image_height = Some(layout::MAX_DIMENSION);
	limits.max_alloc = Some(layout::MAX_TEXELS * 4);
	reader.limits(limits.clone());

	// As ImageReader::decode, with the size checked in between
	let mut decoder = reader.into_decoder().map_err(|e| map_error(container, e))?;
	limits.reserve(decoder.total_bytes()).and_then(|()| decoder.set_limits(limits)).map_err(|e| map_error(container, e))?;
	let (width, height) = decoder.dimensions();
	layout::check_dimensions(container, width, height, 1, 1)?;
	if container == Container::Jpeg && u64::from(width) * u64::from(height) > bytes.len() as u64 * JPEG_TEXELS_A_BYTE {
		return Err(ImageError::Corrupt { container, detail: format!("{} bytes can't hold {width}x{height} texels", bytes.len()) });
	}
	let decoded = image::DynamicImage::from_decoder(decoder).map_err(|e| map_error(container, e))?;
	let source_alpha = decoded.color().has_alpha();
	// Moves the buffer when the image already is RGBA8
	let rgba = decoded.into_rgba8().into_raw();
	let has_alpha = source_alpha && pixel::any_transparent_rgba8(&rgba);

	Ok(Image {
		width,
		height,
		format: PixelFormat::Rgba8,
		container,
		levels: vec![rgba],
		has_alpha,
		srgb: None,
		depth: 1,
		layers: 1,
		cube: false,
		premultiplied_alpha: false,
		dxt5nm: false,
		metadata: Vec::new(),
	})
}

/// A PNG read a row at a time: the texels [`decode`] gives (RGBA8, bit for bit), without holding the
/// whole image. 8-bit, non-interlaced PNGs only ([`png_rows`]).
pub struct PngRows<'a> {
	reader: png::Reader<Cursor<&'a [u8]>>,
	width: u32,
	height: u32,
	/// Samples a texel the reader gives (gray, gray + alpha, RGB, RGBA)
	samples: usize,
	transparent: bool,
	row: Vec<u8>,
}

/// [`PngRows`] of a PNG [`decode`] would read as 8 bits a channel, not interlaced (the `png` decoder
/// the `image` crate uses, with its transformation: palettes and transparency expanded, bit depths
/// under 8 widened); `None` for anything else, which [`decode`] reads whole (16-bit and interlaced
/// PNGs, other containers) or reports.
pub fn png_rows(bytes: &[u8]) -> Option<PngRows<'_>> {
	if crate::sniff(bytes) != Some(Container::Png) {
		return None;
	}
	let limits = png::Limits { bytes: usize::try_from(layout::MAX_TEXELS * 4).unwrap_or(usize::MAX) };
	let mut decoder = png::Decoder::new_with_limits(Cursor::new(bytes), limits);
	decoder.set_transformations(png::Transformations::EXPAND);
	let reader = decoder.read_info().ok()?;
	let (width, height) = (reader.info().width, reader.info().height);
	if reader.info().interlaced || layout::check_dimensions(Container::Png, width, height, 1, 1).is_err() {
		return None;
	}
	let samples = match reader.output_color_type() {
		(png::ColorType::Grayscale, png::BitDepth::Eight) => 1,
		(png::ColorType::GrayscaleAlpha, png::BitDepth::Eight) => 2,
		(png::ColorType::Rgb, png::BitDepth::Eight) => 3,
		(png::ColorType::Rgba, png::BitDepth::Eight) => 4,
		_ => return None,
	};
	Some(PngRows { reader, width, height, samples, transparent: false, row: vec![0; width as usize * 4] })
}

impl PngRows<'_> {
	pub fn width(&self) -> u32 {
		self.width
	}

	pub fn height(&self) -> u32 {
		self.height
	}

	/// The next row as RGBA8 (gray as R = G = B, opaque where the PNG has no alpha, as
	/// `DynamicImage::into_rgba8` expands them), `None` after the last.
	pub fn next_row(&mut self) -> Result<Option<&[u8]>, ImageError> {
		let Some(row) = self.reader.next_row().map_err(|error| ImageError::Corrupt { container: Container::Png, detail: error.to_string() })? else {
			return Ok(None);
		};
		let data = row.data();
		for (texel, out) in data.chunks_exact(self.samples).zip(self.row.chunks_exact_mut(4)) {
			let rgba = match *texel {
				[l] => [l, l, l, 255],
				[l, a] => [l, l, l, a],
				[r, g, b] => [r, g, b, 255],
				[r, g, b, a] => [r, g, b, a],
				_ => unreachable!("1 to 4 samples"),
			};
			out.copy_from_slice(&rgba);
		}
		if self.samples.is_multiple_of(2) && !self.transparent {
			self.transparent = pixel::any_transparent_rgba8(&self.row);
		}
		Ok(Some(&self.row))
	}

	/// Whether a row read so far has a texel less than opaque ([`Image::has_alpha`] once every row
	/// was read).
	pub fn has_alpha(&self) -> bool {
		self.transparent
	}
}

fn map_error(container: Container, error: image::ImageError) -> ImageError {
	match error {
		image::ImageError::Unsupported(e) => ImageError::Unsupported { container, detail: e.to_string() },
		image::ImageError::Limits(e) => ImageError::Unsupported { container, detail: e.to_string() },
		other => ImageError::Corrupt { container, detail: other.to_string() },
	}
}

/// Heuristic TGA check (TGA has no magic number): a v2 footer, or a plausible header.
pub(crate) fn looks_like_tga(bytes: &[u8]) -> bool {
	if bytes.len() < 18 {
		return false;
	}
	if bytes.len() >= 44 && bytes.ends_with(b"TRUEVISION-XFILE.\0") {
		return true;
	}
	let color_map_type = bytes[1];
	let image_type = bytes[2];
	let color_map_depth = bytes[7];
	let width = u16::from_le_bytes([bytes[12], bytes[13]]);
	let height = u16::from_le_bytes([bytes[14], bytes[15]]);
	let depth = bytes[16];
	let descriptor = bytes[17];

	let mapped = matches!(image_type, 1 | 9);
	let truecolor = matches!(image_type, 2 | 10);
	let gray = matches!(image_type, 3 | 11);
	if color_map_type > 1 || !(mapped || truecolor || gray) || width == 0 || height == 0 || descriptor & 0xc0 != 0 {
		return false;
	}
	if mapped && (color_map_type != 1 || !matches!(color_map_depth, 15 | 16 | 24 | 32) || !matches!(depth, 8 | 16)) {
		return false;
	}
	if truecolor && !matches!(depth, 15 | 16 | 24 | 32) {
		return false;
	}
	if gray && !matches!(depth, 8 | 16) {
		return false;
	}
	// Uncompressed images must contain all their pixels
	if matches!(image_type, 1..=3) {
		let id_len = bytes[0] as usize;
		let map_len = if color_map_type == 1 { u16::from_le_bytes([bytes[5], bytes[6]]) as usize * (color_map_depth as usize).div_ceil(8) } else { 0 };
		let pixels = width as usize * height as usize * (depth as usize).div_ceil(8);
		if bytes.len() < 18 + id_len + map_len + pixels {
			return false;
		}
	}
	true
}

#[cfg(test)]
mod tests {
	use super::*;

	/// A PNG of `width` x `height` written by the png crate: `color`, 8 or 16 bits, an optional
	/// palette and transparency chunk.
	fn png(width: u32, height: u32, color: png::ColorType, depth: png::BitDepth, data: &[u8], palette: Option<&[u8]>, trns: Option<&[u8]>) -> Vec<u8> {
		let mut out = Vec::new();
		{
			let mut encoder = png::Encoder::new(&mut out, width, height);
			encoder.set_color(color);
			encoder.set_depth(depth);
			if let Some(palette) = palette {
				encoder.set_palette(palette.to_vec());
			}
			if let Some(trns) = trns {
				encoder.set_trns(trns.to_vec());
			}
			let mut writer = encoder.write_header().unwrap();
			writer.write_image_data(data).unwrap();
		}
		out
	}

	/// A JPEG of `width` x `height` whose texels are `texel` of their place, claiming a size of `claimed`.
	fn jpeg(width: u32, height: u32, quality: u8, claimed: (u16, u16), texel: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
		let texels: Vec<u8> = (0..height).flat_map(|y| (0..width).map(move |x| (x, y))).flat_map(|(x, y)| texel(x, y)).collect();
		let mut out = Vec::new();
		image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality).encode(&texels, width, height, image::ExtendedColorType::Rgb8).unwrap();
		// the frame header: marker, length, bits a sample, height, width
		let frame = out.windows(2).position(|marker| marker == [0xff, 0xc0]).expect("a baseline frame");
		out[frame + 5..frame + 7].copy_from_slice(&claimed.1.to_be_bytes());
		out[frame + 7..frame + 9].copy_from_slice(&claimed.0.to_be_bytes());
		out
	}

	/// An image is refused by the size its header claims before its texels are read, and a JPEG by one that its
	/// file can't hold. The smallest JPEG there is of a size, one colour, and one cut in half are still read.
	#[test]
	fn a_claimed_size_is_checked_before_the_texels() {
		let noise = |x: u32, y: u32| [(x * 37 + y * 91) as u8, (x * y) as u8, (x ^ y) as u8];
		// Without its texels: a PNG's rows would be missed only after the size
		let rows = png(1, 1, png::ColorType::Rgb, png::BitDepth::Eight, &[1, 2, 3], None, None);
		let mut large = rows.clone();
		large[16..20].copy_from_slice(&35_000u32.to_be_bytes());
		large[20..24].copy_from_slice(&35_000u32.to_be_bytes());
		let mut crc = flate2::Crc::new();
		crc.update(&large[12..29]);
		large[29..33].copy_from_slice(&crc.sum().to_be_bytes());
		let error = |bytes: &[u8]| crate::decode(bytes).unwrap_err().to_string();
		assert_eq!(error(&large), "unsupported Png image: too large: 1225000000 texels");

		let lying = jpeg(64, 64, 75, (4096, 4096), noise);
		assert_eq!(error(&lying), format!("corrupt Jpeg image: {} bytes can't hold 4096x4096 texels", lying.len()));
		assert_eq!(error(&jpeg(64, 64, 75, (35_000, 35_000), noise)), "unsupported Jpeg image: too large: 1225000000 texels");

		let plain = jpeg(2048, 1024, 1, (2048, 1024), |_, _| [128; 3]);
		assert!(crate::decode(&plain).is_ok(), "{} bytes", plain.len());
		let whole = jpeg(256, 256, 75, (256, 256), noise);
		assert_eq!(crate::decode(&whole[..whole.len() / 2]).unwrap().height, 256);
	}

	/// png_rows gives the texels decode gives, row by row, and the same transparency: gray, gray and
	/// alpha, RGB (with and without a transparent colour), RGBA, palettes with transparency, 2-bit
	/// gray; 16-bit PNGs and other containers are left to decode.
	#[test]
	fn png_rows_match_decode() {
		let (width, height) = (7u32, 5u32);
		let n = (width * height) as usize;
		let bytes = |samples: usize| -> Vec<u8> { (0..n * samples).map(|i| (i * 37 % 256) as u8).collect() };
		let packed2: Vec<u8> = (0..height).flat_map(|y| [(y * 51) as u8, 0b1110_0100]).collect();
		let cases: Vec<(&str, Vec<u8>)> = vec![
			("gray", png(width, height, png::ColorType::Grayscale, png::BitDepth::Eight, &bytes(1), None, None)),
			("gray2", png(width, height, png::ColorType::Grayscale, png::BitDepth::Two, &packed2, None, None)),
			("gray-alpha", png(width, height, png::ColorType::GrayscaleAlpha, png::BitDepth::Eight, &bytes(2), None, None)),
			("rgb", png(width, height, png::ColorType::Rgb, png::BitDepth::Eight, &bytes(3), None, None)),
			("rgb-trns", png(width, height, png::ColorType::Rgb, png::BitDepth::Eight, &bytes(3), None, Some(&[0, 37, 0, 74, 0, 111]))),
			("rgba", png(width, height, png::ColorType::Rgba, png::BitDepth::Eight, &bytes(4), None, None)),
			("rgba-opaque", png(width, height, png::ColorType::Rgba, png::BitDepth::Eight, &(0..n * 4).map(|i| if i % 4 == 3 { 255 } else { i as u8 }).collect::<Vec<u8>>(), None, None)),
			("palette", png(width, height, png::ColorType::Indexed, png::BitDepth::Eight, &(0..n).map(|i| (i % 4) as u8).collect::<Vec<u8>>(), Some(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 9, 9]), Some(&[255, 128]))),
		];
		for (name, file) in cases {
			let whole = crate::decode(&file).unwrap();
			let mut rows = png_rows(&file).unwrap_or_else(|| panic!("{name}: streamed"));
			assert_eq!((rows.width(), rows.height()), (width, height), "{name}");
			let mut texels = Vec::new();
			while let Some(row) = rows.next_row().unwrap() {
				texels.extend_from_slice(row);
			}
			assert_eq!(texels, whole.levels[0], "{name}");
			assert_eq!(rows.has_alpha(), whole.has_alpha, "{name}");
		}
		let deep = png(width, height, png::ColorType::Rgb, png::BitDepth::Sixteen, &bytes(6), None, None);
		assert!(png_rows(&deep).is_none() && crate::decode(&deep).is_ok());
		assert!(png_rows(b"not a png").is_none());
	}
}
