//! Dynamic text support: the bundled DejaVu Sans Mono font is rasterised once into a
//! single-channel atlas which the 2D pipeline samples as a coverage mask.

use crate::error::{RendererError, Result};
use std::collections::HashMap;

/// The font is rasterised at this pixel size and scaled to the requested size when drawn.
/// A high base size keeps the atlas crisp when text is scaled up or down.
pub(crate) const BASE_FONT_SIZE: f32 = 48.0;
const ATLAS_WIDTH: u32 = 512;
const GLYPH_PADDING: u32 = 2;
const FIRST_CHAR: u32 = 32;
const LAST_CHAR: u32 = 126;

const FONT_BYTES: &[u8] = include_bytes!("../assets/fonts/DejaVuSansMono.ttf");

#[derive(Debug, Clone)]
pub(crate) struct Glyph {
    /// Atlas texture coordinates `[u0, v0, u1, v1]`.
    pub uv: [f32; 4],
    /// Bitmap size in base-font pixels.
    pub width: f32,
    pub height: f32,
    /// Left bearing relative to the pen position in base-font pixels.
    pub xmin: f32,
    /// Offset of the glyph's bottom edge above the baseline, in base-font pixels (positive up).
    pub ymin: f32,
    pub advance: f32,
}

pub(crate) struct TextRenderer {
    glyphs: HashMap<char, Glyph>,
    fallback: Glyph,
    ascent: f32,
    line_height: f32,
}

impl TextRenderer {
    /// Rasterises the bundled ASCII glyph set and returns the renderer plus R8 atlas pixels.
    pub fn build() -> Result<(Self, Vec<u8>, u32, u32)> {
        let font = fontdue::Font::from_bytes(
            FONT_BYTES,
            fontdue::FontSettings {
                scale: BASE_FONT_SIZE,
                ..fontdue::FontSettings::default()
            },
        )
        .map_err(|e| RendererError::Message(format!("failed to parse bundled font: {e}")))?;

        let line_metrics = font
            .horizontal_line_metrics(BASE_FONT_SIZE)
            .ok_or_else(|| RendererError::Message("bundled font has no line metrics".into()))?;

        struct Raster {
            ch: char,
            metrics: fontdue::Metrics,
            bitmap: Vec<u8>,
        }

        let mut rasters = Vec::new();
        for code in FIRST_CHAR..=LAST_CHAR {
            let ch = char::from_u32(code).unwrap();
            let (metrics, bitmap) = font.rasterize(ch, BASE_FONT_SIZE);
            rasters.push(Raster {
                ch,
                metrics,
                bitmap,
            });
        }

        // Shelf packing into a fixed-width atlas; height is grown as needed.
        let mut x = GLYPH_PADDING;
        let mut y = GLYPH_PADDING;
        let mut row_height = 0u32;
        let mut placements: Vec<(usize, u32, u32)> = Vec::with_capacity(rasters.len());
        for (index, raster) in rasters.iter().enumerate() {
            let w = raster.metrics.width as u32;
            let h = raster.metrics.height as u32;
            if w == 0 || h == 0 {
                placements.push((index, 0, 0));
                continue;
            }
            if x + w + GLYPH_PADDING > ATLAS_WIDTH {
                x = GLYPH_PADDING;
                y += row_height + GLYPH_PADDING;
                row_height = 0;
            }
            placements.push((index, x, y));
            x += w + GLYPH_PADDING;
            row_height = row_height.max(h);
        }
        let used_height = y + row_height + GLYPH_PADDING;
        let atlas_height = used_height.next_power_of_two().max(64).min(4096);
        let mut atlas = vec![0u8; (ATLAS_WIDTH * atlas_height) as usize];

        let mut glyphs = HashMap::new();
        for (raster, (index, gx, gy)) in rasters.iter().zip(placements.iter()) {
            let _ = index;
            let m = &raster.metrics;
            let w = m.width as u32;
            let h = m.height as u32;
            let (gx, gy) = (*gx, *gy);
            let uv = if w == 0 || h == 0 {
                [0.0; 4]
            } else {
                for row in 0..h {
                    let src = (row * w) as usize;
                    let dst = ((gy + row) * ATLAS_WIDTH + gx) as usize;
                    atlas[dst..dst + w as usize]
                        .copy_from_slice(&raster.bitmap[src..src + w as usize]);
                }
                [
                    gx as f32 / ATLAS_WIDTH as f32,
                    gy as f32 / atlas_height as f32,
                    (gx + w) as f32 / ATLAS_WIDTH as f32,
                    (gy + h) as f32 / atlas_height as f32,
                ]
            };
            glyphs.insert(
                raster.ch,
                Glyph {
                    uv,
                    width: m.width as f32,
                    height: m.height as f32,
                    xmin: m.xmin as f32,
                    ymin: m.ymin as f32,
                    advance: m.advance_width,
                },
            );
        }

        let fallback = glyphs.get(&'?').cloned().unwrap_or_else(|| Glyph {
            uv: [0.0; 4],
            width: 0.0,
            height: 0.0,
            xmin: 0.0,
            ymin: 0.0,
            advance: BASE_FONT_SIZE * 0.6,
        });

        Ok((
            Self {
                glyphs,
                fallback,
                ascent: line_metrics.ascent,
                line_height: line_metrics.new_line_size,
            },
            atlas,
            ATLAS_WIDTH,
            atlas_height,
        ))
    }

    pub fn glyph(&self, ch: char) -> &Glyph {
        self.glyphs.get(&ch).unwrap_or(&self.fallback)
    }

    /// Width in pixels of the widest line in `text`.
    pub fn measure_text(&self, text: &str, size_px: f32) -> f32 {
        let scale = size_px / BASE_FONT_SIZE;
        let mut max_width = 0.0f32;
        let mut line_width = 0.0f32;
        for ch in text.chars() {
            if ch == '\n' {
                max_width = max_width.max(line_width);
                line_width = 0.0;
                continue;
            }
            if ch == '\r' {
                continue;
            }
            line_width += self.glyph(ch).advance * scale;
        }
        max_width.max(line_width)
    }

    pub fn ascent(&self, size_px: f32) -> f32 {
        self.ascent * size_px / BASE_FONT_SIZE
    }

    pub fn line_height(&self, size_px: f32) -> f32 {
        self.line_height * size_px / BASE_FONT_SIZE
    }
}
