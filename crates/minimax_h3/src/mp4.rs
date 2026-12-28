//! Writes a clip as an H.264 MP4 with OpenH264, which is compiled into the app, so
//! nothing has to be installed. Frames are RGB bytes, one picture each, at 24 fps.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use mp4::{AvcConfig, FourCC, MediaConfig, Mp4Config, Mp4Sample, Mp4Writer, TrackConfig, TrackType};
use openh264::encoder::{BitRate, Encoder, EncoderConfig, FrameRate};
use openh264::formats::{RgbSliceU8, YUVBuffer};
use openh264::{nal_units, OpenH264API};

pub const FPS: u32 = 24;

const NAL_IDR: u8 = 5;
const NAL_SPS: u8 = 7;
const NAL_PPS: u8 = 8;
const NAL_AUD: u8 = 9;

/// One encoded picture: length-prefixed NAL units, as MP4 stores them.
struct Picture {
    sync: bool,
    bytes: Vec<u8>,
}

/// Writes `frames` (RGB, `width * height * 3` bytes each) to `path`.
pub fn write(path: &Path, width: usize, height: usize, frames: &[Vec<u8>]) -> Result<(), Box<dyn std::error::Error>> {
    if width % 2 != 0 || height % 2 != 0 {
        return Err("H.264 needs an even width and height".into());
    }
    if frames.is_empty() {
        return Err("there are no frames to write".into());
    }
    let pixels = (width * height) as f64;
    let config = EncoderConfig::new()
        .bitrate(BitRate::from_bps((pixels * FPS as f64 * 0.3) as u32))
        .max_frame_rate(FrameRate::from_hz(FPS as f32));
    let mut encoder = Encoder::with_api_config(OpenH264API::from_source(), config)?;

    let mut pictures = Vec::with_capacity(frames.len());
    let (mut sps, mut pps) = (Vec::new(), Vec::new());
    for frame in frames {
        let yuv = YUVBuffer::from_rgb8_source(RgbSliceU8::new(frame, (width, height)));
        let stream = encoder.encode(&yuv)?.to_vec();
        let mut picture = Picture { sync: false, bytes: Vec::with_capacity(stream.len()) };
        for unit in nal_units(&stream) {
            // Each unit starts with its start code, 00 00 01 or 00 00 00 01.
            let Some(at) = unit.iter().position(|&b| b == 1).map(|p| p + 1) else { continue };
            let nal = &unit[at..];
            match nal.first().map(|b| b & 0x1f) {
                Some(NAL_SPS) => {
                    if sps.is_empty() {
                        sps = nal.to_vec();
                    }
                }
                Some(NAL_PPS) => {
                    if pps.is_empty() {
                        pps = nal.to_vec();
                    }
                }
                Some(NAL_AUD) | None => {}
                Some(kind) => {
                    picture.sync |= kind == NAL_IDR;
                    picture.bytes.extend((nal.len() as u32).to_be_bytes());
                    picture.bytes.extend(nal);
                }
            }
        }
        pictures.push(picture);
    }
    if sps.is_empty() || pps.is_empty() {
        return Err("the encoder gave no parameter sets".into());
    }

    let file = BufWriter::new(File::create(path)?);
    let brands = [*b"isom", *b"iso2", *b"avc1", *b"mp41"].map(FourCC::from);
    let mut writer = Mp4Writer::write_start(file, &Mp4Config { major_brand: brands[0], minor_version: 512, compatible_brands: brands.to_vec(), timescale: FPS })?;
    writer.add_track(&TrackConfig {
        track_type: TrackType::Video,
        timescale: FPS,
        language: "und".into(),
        media_conf: MediaConfig::AvcConfig(AvcConfig { width: width as u16, height: height as u16, seq_param_set: sps, pic_param_set: pps }),
    })?;
    for (i, picture) in pictures.into_iter().enumerate() {
        writer.write_sample(
            1,
            &Mp4Sample { start_time: i as u64, duration: 1, rendering_offset: 0, is_sync: picture.sync, bytes: picture.bytes.into() },
        )?;
    }
    writer.write_end()?;
    Ok(())
}
