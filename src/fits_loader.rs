use fitsio::hdu::{FitsHdu, HduInfo};
use fitsio::images::{ImageDescription, ImageType};
use fitsio::sys;
use fitsio::FitsFile;
use std::ffi::CString;
use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::os::raw::{c_char, c_int, c_long, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

const LARGE_IMAGE_THRESHOLD: usize = 10_000;
const INITIAL_TILE_SIZE: usize = 5_000;
static EXTRACTION_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageRegion {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

pub struct FitsSource {
    path: PathBuf,
    pub width: usize,
    pub height: usize,
    leading_axes: usize,
    pub stretch: (f64, f64),
    pub min_max: (f64, f64),
    pub wcs: Option<WcsTransform>,
    pub unit: Option<String>,
    pub header: Vec<String>,
}

pub struct FitsTile {
    pub region: ImageRegion,
    pub sample_width: usize,
    pub sample_height: usize,
    pub stride_x: usize,
    pub stride_y: usize,
    pub values: Vec<f64>,
}

pub struct WcsTransform {
    reference_pixel: (f64, f64),
    reference_world: (f64, f64),
    increment: (f64, f64),
    rotation: f64,
    projection: String,
    axes: (String, String),
}

impl WcsTransform {
    pub fn overlay_mapping(&self, target: &Self) -> Option<(f64, f64, f64, f64)> {
        let near = |a: f64, b: f64| (a - b).abs() <= a.abs().max(b.abs()).max(1.0) * 1e-8;
        if self.projection != target.projection
            || self.axes != target.axes
            || !near(self.rotation, target.rotation)
        {
            return None;
        }
        let scale_x = self.increment.0 / target.increment.0;
        let scale_y = self.increment.1 / target.increment.1;
        if !scale_x.is_finite() || !scale_y.is_finite() || scale_x <= 0.0 || scale_y <= 0.0 {
            return None;
        }
        let target_ref = target.world_to_pixel(self.reference_world.0, self.reference_world.1)?;
        Some((
            target_ref.0 - self.reference_pixel.0 * scale_x,
            target_ref.1 - self.reference_pixel.1 * scale_y,
            scale_x,
            scale_y,
        ))
    }

    pub fn pixel_scale_x(&self) -> f64 {
        self.increment.0.abs()
    }

    pub fn pixel_scale_y(&self) -> f64 {
        self.increment.1.abs()
    }

    pub fn pixel_to_world(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let mut projection = self
            .projection
            .bytes()
            .map(|byte| byte as c_char)
            .chain([0])
            .collect::<Vec<_>>();
        let mut world_x = 0.0;
        let mut world_y = 0.0;
        let mut status = 0;
        unsafe {
            sys::ffwldp(
                x,
                y,
                self.reference_world.0,
                self.reference_world.1,
                self.reference_pixel.0,
                self.reference_pixel.1,
                self.increment.0,
                self.increment.1,
                self.rotation,
                projection.as_mut_ptr(),
                &mut world_x,
                &mut world_y,
                &mut status,
            );
        }
        fitsio::errors::check_status(status).ok()?;
        Some((world_x, world_y))
    }

    pub fn world_to_pixel(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let mut projection = self
            .projection
            .bytes()
            .map(|byte| byte as c_char)
            .chain([0])
            .collect::<Vec<_>>();
        let mut pixel_x = 0.0;
        let mut pixel_y = 0.0;
        let mut status = 0;
        unsafe {
            sys::ffxypx(
                x,
                y,
                self.reference_world.0,
                self.reference_world.1,
                self.reference_pixel.0,
                self.reference_pixel.1,
                self.increment.0,
                self.increment.1,
                self.rotation,
                projection.as_mut_ptr(),
                &mut pixel_x,
                &mut pixel_y,
                &mut status,
            );
        }
        fitsio::errors::check_status(status).ok()?;
        Some((pixel_x, pixel_y))
    }
}

impl FitsSource {
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn open(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let header = read_header(File::open(&path)?)?;
        let mut file = FitsFile::open(&path)?;
        let hdu = file.primary_hdu()?;
        let (width, height, leading_axes) = match &hdu.info {
            HduInfo::ImageInfo { shape, .. } if shape.len() >= 2 => (
                shape[shape.len() - 1],
                shape[shape.len() - 2],
                shape.len() - 2,
            ),
            HduInfo::ImageInfo { .. } => anyhow::bail!("Image must have at least 2 dimensions"),
            _ => anyhow::bail!("Primary HDU is not an image"),
        };
        if width == 0 || height == 0 {
            anyhow::bail!("Image dimensions must be nonzero");
        }
        let (stretch, min_max) = sample_stretch(&mut file, &hdu, width, height, leading_axes)?;
        let wcs = parse_wcs(&header);
        let unit = header_string(&header, "BUNIT");

        Ok(Self {
            path,
            width,
            height,
            leading_axes,
            stretch,
            min_max,
            wcs,
            unit,
            header,
        })
    }

    pub fn is_large(&self) -> bool {
        self.width.max(self.height) > LARGE_IMAGE_THRESHOLD
    }

    pub fn initial_region(&self) -> ImageRegion {
        if !self.is_large() {
            return ImageRegion {
                x: 0,
                y: 0,
                width: self.width,
                height: self.height,
            };
        }

        let width = self.width.min(INITIAL_TILE_SIZE);
        let height = self.height.min(INITIAL_TILE_SIZE);
        ImageRegion {
            x: (self.width - width) / 2,
            y: (self.height - height) / 2,
            width,
            height,
        }
    }

    pub fn read_region(&self, region: ImageRegion, display_scale: f32) -> anyhow::Result<FitsTile> {
        if region.width == 0
            || region.height == 0
            || region.x + region.width > self.width
            || region.y + region.height > self.height
        {
            anyhow::bail!("Image region is outside the FITS image");
        }

        let stride_x = sampling_stride(region.width, display_scale);
        let stride_y = sampling_stride(region.height, display_scale);
        let sample_width = (region.width - 1) / stride_x + 1;
        let sample_height = (region.height - 1) / stride_y + 1;
        let raw = read_sampled_region(
            &self.path,
            self.leading_axes,
            region,
            stride_x,
            stride_y,
            sample_width,
            sample_height,
        )?;

        Ok(FitsTile {
            region,
            sample_width,
            sample_height,
            stride_x,
            stride_y,
            values: raw,
        })
    }

    pub fn scan_min_max(&self) -> anyhow::Result<(f64, f64)> {
        // ken: scan at most 1M doubles per chunk; lower this if measured memory requires it.
        let rows_per_chunk = (1_000_000 / self.width).max(1);
        let mut file = FitsFile::open(&self.path)?;
        let hdu = file.primary_hdu()?;
        let (mut minimum, mut maximum) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut y = 0;
        while y < self.height {
            let height = (self.height - y).min(rows_per_chunk);
            let region = ImageRegion {
                x: 0,
                y,
                width: self.width,
                height,
            };
            let ranges = region_ranges(self.leading_axes, region);
            let range_refs: Vec<_> = ranges.iter().collect();
            let values: Vec<f64> = hdu.read_region(&mut file, &range_refs)?;
            for value in values.into_iter().filter(|value| value.is_finite()) {
                minimum = minimum.min(value);
                maximum = maximum.max(value);
            }
            y += height;
        }
        if !minimum.is_finite() {
            anyhow::bail!("Image has no finite pixel values");
        }
        Ok((minimum, maximum))
    }

    pub fn extract_region(&self, region: ImageRegion) -> anyhow::Result<PathBuf> {
        if region.width == 0
            || region.height == 0
            || region
                .x
                .checked_add(region.width)
                .is_none_or(|x| x > self.width)
            || region
                .y
                .checked_add(region.height)
                .is_none_or(|y| y > self.height)
        {
            anyhow::bail!("Image region is outside the FITS image");
        }
        let path = std::env::temp_dir().join(format!(
            "frits-extract-{}-{}.fits",
            std::process::id(),
            EXTRACTION_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let has_checksums = self.header.iter().any(|card| {
            matches!(card.get(..8).unwrap_or("").trim(), "CHECKSUM" | "DATASUM")
        });
        let values = read_sampled_region(
            &self.path,
            self.leading_axes,
            region,
            1,
            1,
            region.width,
            region.height,
        )?;
        let description = ImageDescription {
            data_type: ImageType::Double,
            dimensions: &[region.height, region.width],
        };
        let mut output = FitsFile::create(&path)
            .with_custom_primary(&description)
            .open()?;
        let hdu = output.primary_hdu()?;
        hdu.write_image(&mut output, &values)?;
        for card in &self.header {
            let key = card.get(..8).unwrap_or("").trim();
            if key.is_empty()
                || matches!(
                    key,
                    "SIMPLE"
                        | "BITPIX"
                        | "NAXIS"
                        | "NAXIS1"
                        | "NAXIS2"
                        | "END"
                        | "COMMENT"
                        | "HISTORY"
                )
            {
                continue;
            }
            let Some(value) = card.get(10..) else {
                continue;
            };
            let value = value.split("/").next().unwrap_or("").trim();
            if key == "CRPIX1" || key == "CRPIX2" {
                if let Some(v) = fits_number(value) {
                    hdu.write_key(
                        &mut output,
                        key,
                        v - if key == "CRPIX1" {
                            region.x as f64
                        } else {
                            region.y as f64
                        },
                    )?;
                }
            } else if let Ok(v) = value.parse::<i64>() {
                hdu.write_key(&mut output, key, v)?;
            } else if let Some(v) = fits_number(value) {
                hdu.write_key(&mut output, key, v)?;
            } else if value.starts_with('\'') {
                hdu.write_key(
                    &mut output,
                    key,
                    value.trim_matches('\'').trim().to_string(),
                )?;
            }
        }
        if has_checksums {
            let mut status = 0;
            unsafe {
                sys::ffpcks(output.as_raw(), &mut status);
            }
            fitsio::errors::check_status(status)?;
        }
        Ok(path)
    }
}

pub fn sampling_stride(source_pixels: usize, display_scale: f32) -> usize {
    let display_pixels =
        ((source_pixels as f64 * display_scale as f64).ceil() as usize).clamp(1, source_pixels);
    (source_pixels - 1) / display_pixels + 1
}

fn header_value<'a>(header: &'a [String], key: &str) -> Option<&'a str> {
    header.iter().find_map(|card| {
        if card.get(..8)?.trim() != key {
            return None;
        }
        let value = card.get(10..)?;
        let mut quoted = false;
        let mut chars = value.char_indices().peekable();
        while let Some((index, character)) = chars.next() {
            if character == '\'' {
                if quoted && chars.peek().is_some_and(|(_, next)| *next == '\'') {
                    chars.next();
                } else {
                    quoted = !quoted;
                }
            } else if character == '/' && !quoted {
                return Some(value[..index].trim());
            }
        }
        Some(value.trim())
    })
}

fn header_number(header: &[String], key: &str) -> Option<f64> {
    fits_number(header_value(header, key)?)
}

fn fits_number(value: &str) -> Option<f64> {
    value.replace(['D', 'd'], "E").parse().ok()
}

fn header_string(header: &[String], key: &str) -> Option<String> {
    let value = header_value(header, key)?;
    let value = value.strip_prefix('\'')?.split('\'').next()?;
    Some(value.trim().to_string())
}

fn degrees_factor(unit: Option<String>) -> Option<f64> {
    match unit?.trim().to_ascii_lowercase().as_str() {
        "" | "deg" | "degree" | "degrees" => Some(1.0),
        "rad" | "radian" | "radians" => Some(180.0 / std::f64::consts::PI),
        "arcmin" | "arcminute" => Some(1.0 / 60.0),
        "arcsec" | "arcsecond" => Some(1.0 / 3600.0),
        "mas" => Some(1.0 / 3_600_000.0),
        _ => None,
    }
}

fn parse_wcs(header: &[String]) -> Option<WcsTransform> {
    let reference_pixel = (
        header_number(header, "CRPIX1")?,
        header_number(header, "CRPIX2")?,
    );
    let ctype_x = header_string(header, "CTYPE1").unwrap_or_default();
    let ctype_y = header_string(header, "CTYPE2").unwrap_or_default();
    let unit_x = header_string(header, "CUNIT1");
    let unit_y = header_string(header, "CUNIT2");
    let axis_x_is_angular = ctype_x.starts_with("RA")
        || ctype_x.starts_with("GLON")
        || ctype_x.starts_with("ELON")
        || unit_x.is_some();
    let axis_y_is_angular = ctype_y.starts_with("DEC")
        || ctype_y.starts_with("GLAT")
        || ctype_y.starts_with("ELAT")
        || unit_y.is_some();
    if !axis_x_is_angular || !axis_y_is_angular {
        return None;
    }
    let unit_x = degrees_factor(unit_x.or(Some("deg".into())))?;
    let unit_y = degrees_factor(unit_y.or(Some("deg".into())))?;
    let reference_world = (
        header_number(header, "CRVAL1")? * unit_x,
        header_number(header, "CRVAL2")? * unit_y,
    );

    let ctype = if ctype_x.is_empty() {
        ctype_y.clone()
    } else {
        ctype_x.clone()
    };
    let projection = [
        "-CAR", "-SIN", "-TAN", "-ARC", "-NCP", "-GLS", "-MER", "-AIT", "-STG",
    ]
    .into_iter()
    .find(|projection| ctype.contains(projection))
    .or_else(|| (!ctype.contains('-')).then_some("-CAR"))?
    .to_string();

    let has_cd = ["CD1_1", "CD1_2", "CD2_1", "CD2_2"]
        .iter()
        .any(|key| header_number(header, key).is_some());
    let has_pc = ["PC1_1", "PC1_2", "PC2_1", "PC2_2"]
        .iter()
        .any(|key| header_number(header, key).is_some());
    let (increment, rotation) = if has_cd || has_pc {
        let (cdelt_x, cdelt_y) = (
            header_number(header, "CDELT1").unwrap_or(1.0) * unit_x,
            header_number(header, "CDELT2").unwrap_or(1.0) * unit_y,
        );
        let matrix = if has_cd {
            (
                header_number(header, "CD1_1").unwrap_or(0.0) * unit_x,
                header_number(header, "CD1_2").unwrap_or(0.0) * unit_x,
                header_number(header, "CD2_1").unwrap_or(0.0) * unit_y,
                header_number(header, "CD2_2").unwrap_or(0.0) * unit_y,
            )
        } else {
            (
                cdelt_x * header_number(header, "PC1_1").unwrap_or(1.0),
                cdelt_x * header_number(header, "PC1_2").unwrap_or(0.0),
                cdelt_y * header_number(header, "PC2_1").unwrap_or(0.0),
                cdelt_y * header_number(header, "PC2_2").unwrap_or(1.0),
            )
        };
        decompose_matrix(matrix)?
    } else {
        (
            (
                header_number(header, "CDELT1").unwrap_or(1.0) * unit_x,
                header_number(header, "CDELT2").unwrap_or(1.0) * unit_y,
            ),
            header_number(header, "CROTA2").unwrap_or(0.0),
        )
    };

    Some(WcsTransform {
        reference_pixel,
        reference_world,
        increment,
        rotation,
        projection,
        axes: (ctype_x, ctype_y),
    })
}

fn decompose_matrix(matrix: (f64, f64, f64, f64)) -> Option<((f64, f64), f64)> {
    let (cd11, cd12, cd21, cd22) = matrix;
    let xinc = cd11.hypot(cd21);
    if xinc == 0.0 {
        return None;
    }
    let rotation = cd21.atan2(cd11);
    let yinc = -cd12 * rotation.sin() + cd22 * rotation.cos();
    let error = (cd12 + yinc * rotation.sin())
        .abs()
        .max((cd22 - yinc * rotation.cos()).abs());
    if error
        > matrix
            .0
            .abs()
            .max(matrix.1.abs())
            .max(matrix.2.abs())
            .max(matrix.3.abs())
            * 1e-6
    {
        return None;
    }
    Some(((xinc, yinc), rotation.to_degrees()))
}

fn read_sampled_region(
    path: &Path,
    leading_axes: usize,
    region: ImageRegion,
    stride_x: usize,
    stride_y: usize,
    sample_width: usize,
    sample_height: usize,
) -> anyhow::Result<Vec<f64>> {
    let path = path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("FITS path is not valid UTF-8"))?;
    let filename = CString::new(path)?;
    let mut first_pixel = vec![1 as c_long; leading_axes + 2];
    let mut last_pixel = vec![1 as c_long; leading_axes + 2];
    let mut increment = vec![1 as c_long; leading_axes + 2];
    first_pixel[0] = (region.x + 1) as c_long;
    first_pixel[1] = (region.y + 1) as c_long;
    last_pixel[0] = (region.x + region.width) as c_long;
    last_pixel[1] = (region.y + region.height) as c_long;
    increment[0] = stride_x as c_long;
    increment[1] = stride_y as c_long;
    let count = sample_width
        .checked_mul(sample_height)
        .ok_or_else(|| anyhow::anyhow!("Sampled image dimensions overflow"))?;
    let mut values = vec![0.0; count];

    let mut file = ptr::null_mut();
    let mut status = 0;
    unsafe {
        sys::ffopen(
            &mut file,
            filename.as_ptr(),
            sys::READONLY as c_int,
            &mut status,
        );
    }
    fitsio::errors::check_status(status)?;

    let mut any_null = 0;
    status = 0;
    unsafe {
        sys::ffgsv(
            file,
            sys::TDOUBLE as c_int,
            first_pixel.as_mut_ptr(),
            last_pixel.as_mut_ptr(),
            increment.as_mut_ptr(),
            ptr::null_mut(),
            values.as_mut_ptr().cast::<c_void>(),
            &mut any_null,
            &mut status,
        );
    }
    let read_result = fitsio::errors::check_status(status);
    let mut close_status = 0;
    unsafe {
        sys::ffclos(file, &mut close_status);
    }
    read_result?;
    fitsio::errors::check_status(close_status)?;
    Ok(values)
}

fn sample_stretch(
    file: &mut FitsFile,
    hdu: &FitsHdu,
    width: usize,
    height: usize,
    leading_axes: usize,
) -> anyhow::Result<((f64, f64), (f64, f64))> {
    // ken: fixed 11x11 sample grid; densify only if measured stretches miss detail.
    let mut samples = Vec::new();
    for y in sample_axis(height) {
        for x in sample_axis(width) {
            let region = ImageRegion {
                x,
                y,
                width: 1,
                height: 1,
            };
            let ranges = region_ranges(leading_axes, region);
            let range_refs: Vec<_> = ranges.iter().collect();
            let value: Vec<f64> = hdu.read_region(file, &range_refs)?;
            if let Some(value) = value.first().filter(|value| value.is_finite()) {
                samples.push(*value);
            }
        }
    }
    if samples.is_empty() {
        anyhow::bail!("Image has no finite samples");
    }
    samples.sort_by(f64::total_cmp);
    Ok((
        (percentile(&samples, 0.01), percentile(&samples, 0.99)),
        (samples[0], *samples.last().unwrap()),
    ))
}

fn sample_axis(length: usize) -> Vec<usize> {
    let mut indices = (0..=10)
        .map(|step| ((length - 1) as f64 * step as f64 / 10.0).round() as usize)
        .collect::<Vec<_>>();
    indices.dedup();
    indices
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    let index = fraction * (sorted.len() - 1) as f64;
    let lower = index.floor() as usize;
    let upper = index.ceil() as usize;
    sorted[lower] + (sorted[upper] - sorted[lower]) * (index - lower as f64)
}

fn region_ranges(leading_axes: usize, region: ImageRegion) -> Vec<Range<usize>> {
    let mut ranges = vec![
        region.x..region.x + region.width,
        region.y..region.y + region.height,
    ];
    ranges.extend(vec![0..1; leading_axes]);
    ranges
}

fn read_header(mut file: impl Read) -> anyhow::Result<Vec<String>> {
    let mut cards = Vec::new();
    loop {
        let mut block = [0; 2880];
        file.read_exact(&mut block)?;
        for card in block.chunks_exact(80) {
            let keyword = String::from_utf8_lossy(&card[..8]);
            cards.push(String::from_utf8_lossy(card).trim_end().to_string());
            if keyword.trim() == "END" {
                return Ok(cards);
            }
        }
    }
}

pub fn clamp_region(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    width: usize,
    height: usize,
) -> ImageRegion {
    let x = x0.floor().clamp(0.0, (width - 1) as f32) as usize;
    let y = y0.floor().clamp(0.0, (height - 1) as f32) as usize;
    let right = x1.ceil().clamp((x + 1) as f32, width as f32) as usize;
    let bottom = y1.ceil().clamp((y + 1) as f32, height as f32) as usize;
    ImageRegion {
        x,
        y,
        width: right - x,
        height: bottom - y,
    }
}

pub fn region_is_within(inner: ImageRegion, outer: ImageRegion) -> bool {
    inner.x >= outer.x
        && inner.y >= outer.y
        && inner.x + inner.width <= outer.x + outer.width
        && inner.y + inner.height <= outer.y + outer.height
}

#[cfg(test)]
mod tests {
    use super::{
        clamp_region, fits_number, header_string, parse_wcs, percentile, read_header,
        region_is_within, FitsSource, ImageRegion,
    };
    use fitsio::images::{ImageDescription, ImageType};
    use fitsio::FitsFile;
    use std::io::Cursor;

    #[test]
    fn reads_header_cards_through_end() {
        let mut block = [b' '; 2880];
        block[..10].copy_from_slice(b"SIMPLE  = ");
        block[80..83].copy_from_slice(b"END");

        let cards = read_header(Cursor::new(block)).unwrap();

        assert_eq!(cards, ["SIMPLE  =", "END"]);
    }

    #[test]
    fn clamps_viewport_to_image_bounds_and_checks_tile_coverage() {
        let visible = clamp_region(-10.0, 20.0, 80.0, 120.0, 100, 100);
        let tile = ImageRegion {
            x: 0,
            y: 0,
            width: 90,
            height: 100,
        };

        assert_eq!(
            visible,
            ImageRegion {
                x: 0,
                y: 20,
                width: 80,
                height: 80
            }
        );
        assert!(region_is_within(visible, tile));
        assert!(!region_is_within(
            ImageRegion {
                x: 89,
                y: 0,
                width: 11,
                height: 10
            },
            tile
        ));

        assert_eq!(clamp_region(200.0, 200.0, 300.0, 300.0, 100, 100).width, 1);
    }

    #[test]
    fn large_images_start_with_a_centered_five_thousand_tile() {
        let source = super::FitsSource {
            path: Default::default(),
            width: 20_000,
            height: 12_000,
            leading_axes: 0,
            stretch: (0.0, 1.0),
            min_max: (0.0, 1.0),
            wcs: None,
            unit: None,
            header: Vec::new(),
        };

        assert_eq!(
            source.initial_region(),
            ImageRegion {
                x: 7_500,
                y: 3_500,
                width: 5_000,
                height: 5_000,
            }
        );
    }

    #[test]
    fn reads_the_first_plane_of_a_cube() {
        let path = std::env::temp_dir().join(format!(
            "frits-viewer-cube-{}-{}.fits",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let dimensions = [2, 3, 4];
        let description = ImageDescription {
            data_type: ImageType::Double,
            dimensions: &dimensions,
        };
        let mut file = FitsFile::create(&path)
            .with_custom_primary(&description)
            .open()
            .unwrap();
        let hdu = file.primary_hdu().unwrap();
        let values: Vec<f64> = (0..24).map(f64::from).collect();
        hdu.write_image(&mut file, &values).unwrap();
        drop(file);

        let source = FitsSource::open(&path).unwrap();
        assert_eq!((source.width, source.height), (4, 3));
        assert_eq!(source.min_max, (0.0, 11.0));
        let tile = source
            .read_region(
                ImageRegion {
                    x: 1,
                    y: 1,
                    width: 2,
                    height: 2,
                },
                1.0,
            )
            .unwrap();
        let same_pixel = source
            .read_region(
                ImageRegion {
                    x: 1,
                    y: 1,
                    width: 1,
                    height: 1,
                },
                1.0,
            )
            .unwrap();
        let downsized = source
            .read_region(
                ImageRegion {
                    x: 0,
                    y: 0,
                    width: 4,
                    height: 3,
                },
                0.5,
            )
            .unwrap();
        drop(source);
        std::fs::remove_file(path).unwrap();
        assert_eq!(tile.values, [5.0, 6.0, 9.0, 10.0]);
        assert_eq!(same_pixel.values, [5.0]);
        assert_eq!(downsized.values, [0.0, 2.0, 8.0, 10.0]);
        assert_eq!((downsized.sample_width, downsized.sample_height), (2, 2));
    }

    #[test]
    fn scan_min_max_finds_values_between_coarse_samples() {
        let path = std::env::temp_dir().join(format!(
            "frits-viewer-minmax-{}-{}.fits",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let dimensions = [20, 20];
        let description = ImageDescription {
            data_type: ImageType::Double,
            dimensions: &dimensions,
        };
        let mut file = FitsFile::create(&path)
            .with_custom_primary(&description)
            .open()
            .unwrap();
        let hdu = file.primary_hdu().unwrap();
        let mut values = vec![1.0; 400];
        values[21] = 1000.0;
        hdu.write_image(&mut file, &values).unwrap();
        drop(file);

        let source = FitsSource::open(&path).unwrap();
        assert_eq!(source.min_max, (1.0, 1.0));
        assert_eq!(source.scan_min_max().unwrap(), (1.0, 1000.0));
        drop(source);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn converts_reference_and_rotated_pixels_to_wcs_degrees() {
        let card = |key: &str, value: &str| format!("{key:<8}= {value}");
        let header = [
            card("CTYPE1", "'RA---CAR'"),
            card("CTYPE2", "'DEC--CAR'"),
            card("CRPIX1", "1.0"),
            card("CRPIX2", "1.0"),
            card("CRVAL1", "180.0"),
            card("CRVAL2", "45.0"),
            card("CD1_1", "-0.1"),
            card("CD2_2", "0.1"),
        ];
        let wcs = parse_wcs(&header).unwrap();

        assert_eq!(wcs.pixel_to_world(1.0, 1.0), Some((180.0, 45.0)));
        let adjacent = wcs.pixel_to_world(2.0, 2.0).unwrap();
        assert!((adjacent.0 - 179.9).abs() < 1e-10);
        assert!((adjacent.1 - 45.1).abs() < 1e-10);
        let pixel = wcs.world_to_pixel(adjacent.0, adjacent.1).unwrap();
        assert!((pixel.0 - 2.0).abs() < 1e-10);
        assert!((pixel.1 - 2.0).abs() < 1e-10);
    }

    #[test]
    fn maps_compatible_wcs_grids_for_overlay() {
        let card = |key: &str, value: &str| format!("{key:<8}= {value}");
        let base = [
            card("CTYPE1", "'RA---CAR'"),
            card("CTYPE2", "'DEC--CAR'"),
            card("CRPIX1", "1.0"),
            card("CRPIX2", "1.0"),
            card("CRVAL1", "180.0"),
            card("CRVAL2", "45.0"),
            card("CD1_1", "-0.1"),
            card("CD2_2", "0.1"),
        ];
        let shifted = base
            .iter()
            .map(|card| {
                if card.starts_with("CRVAL1") {
                    "CRVAL1  = 179.9".to_string()
                } else {
                    card.clone()
                }
            })
            .collect::<Vec<_>>();
        let reference = parse_wcs(&base).unwrap();
        let image = parse_wcs(&shifted).unwrap();
        let (x, y, scale_x, scale_y) = image.overlay_mapping(&reference).unwrap();
        assert!((x - 1.0).abs() < 1e-8);
        assert!(y.abs() < 1e-8);
        assert!((scale_x - 1.0).abs() < 1e-8);
        assert!((scale_y - 1.0).abs() < 1e-8);
    }

    #[test]
    fn extracted_region_preserves_world_coordinates() {
        let path =
            std::env::temp_dir().join(format!("frits-wcs-extract-{}.fits", std::process::id()));
        let dims = [8, 6];
        let desc = ImageDescription {
            data_type: ImageType::Double,
            dimensions: &dims,
        };
        let mut file = FitsFile::create(&path)
            .overwrite()
            .with_custom_primary(&desc)
            .open()
            .unwrap();
        let hdu = file.primary_hdu().unwrap();
        hdu.write_image(&mut file, &(0..48).map(|v| v as f64).collect::<Vec<_>>())
            .unwrap();
        hdu.write_key(&mut file, "CTYPE1", "RA---TAN").unwrap();
        hdu.write_key(&mut file, "CTYPE2", "DEC--TAN").unwrap();
        hdu.write_key(&mut file, "CRPIX1", 4.0_f64).unwrap();
        hdu.write_key(&mut file, "CRPIX2", 3.0_f64).unwrap();
        hdu.write_key(&mut file, "CRVAL1", 180.0_f64).unwrap();
        hdu.write_key(&mut file, "CRVAL2", 45.0_f64).unwrap();
        hdu.write_key(&mut file, "CDELT1", -0.01_f64).unwrap();
        hdu.write_key(&mut file, "CDELT2", 0.01_f64).unwrap();
        drop(file);

        let mut source = FitsSource::open(&path).unwrap();
        source.header = vec![
            "CTYPE1  = 'RA---TAN'".into(),
            "CTYPE2  = 'DEC--TAN'".into(),
            "CRPIX1  = 4.0D+00".into(),
            "CRPIX2  = 3.0D+00".into(),
            "CRVAL1  = 1.8D+02".into(),
            "CRVAL2  = 4.5D+01".into(),
            "CDELT1  = -1.0D-02".into(),
            "CDELT2  = 1.0D-02".into(),
        ];
        let region = ImageRegion {
            x: 2,
            y: 1,
            width: 4,
            height: 2,
        };
        let extracted_path = source.extract_region(region).unwrap();
        let extracted = FitsSource::open(&extracted_path).unwrap();
        assert_eq!(
            (extracted.width, extracted.height),
            (region.width, region.height)
        );
        let original_wcs = source.wcs.as_ref().unwrap();
        let extracted_wcs = extracted.wcs.as_ref().unwrap();
        for (x, y) in [(3.0, 2.0), (5.0, 3.0), (6.0, 2.0)] {
            let original = original_wcs.pixel_to_world(x, y).unwrap();
            let cutout = extracted_wcs
                .pixel_to_world(x - region.x as f64, y - region.y as f64)
                .unwrap();
            assert!((original.0 - cutout.0).abs() < 1e-8);
            assert!((original.1 - cutout.1).abs() < 1e-8);
        }
        let nested_region = ImageRegion {
            x: 1,
            y: 0,
            width: 2,
            height: 1,
        };
        let nested_path = extracted.extract_region(nested_region).unwrap();
        let nested = FitsSource::open(&nested_path).unwrap();
        let original = original_wcs.pixel_to_world(4.0, 2.0).unwrap();
        let nested_world = nested
            .wcs
            .as_ref()
            .unwrap()
            .pixel_to_world(1.0, 1.0)
            .unwrap();
        assert!((original.0 - nested_world.0).abs() < 1e-8);
        assert!((original.1 - nested_world.1).abs() < 1e-8);
        drop(nested);
        drop(extracted);
        drop(source);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(extracted_path).unwrap();
        std::fs::remove_file(nested_path).unwrap();
    }

    #[test]
    fn percentile_interpolates_between_samples() {
        assert_eq!(percentile(&[0.0, 10.0, 20.0], 0.25), 5.0);
    }

    #[test]
    fn reads_units_containing_slashes() {
        let header = ["BUNIT   = 'Jy/beam' / image brightness".to_string()];
        assert_eq!(header_string(&header, "BUNIT"), Some("Jy/beam".into()));
    }

    #[test]
    fn parses_fits_d_exponents_when_copying_crop_wcs() {
        assert_eq!(fits_number("1.25D+02"), Some(125.0));
        assert_eq!(fits_number("-3.0d-1"), Some(-0.3));
    }
}
