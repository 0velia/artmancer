//! Writes a clip as an H.264 MP4 with OpenH264, which is compiled into the app, so
//! nothing has to be installed. Sound, when there is some, is 32 kHz stereo 16-bit PCM and
//! becomes an AAC track written with libfdk-aac, also compiled in. Frames are RGB bytes,
//! one picture each, at 24 fps.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use fdk_aac::enc::{AudioObjectType as FdkObjectType, BitRate, ChannelMode, Encoder, EncoderParams, Transport};
use mp4::{
    AacConfig, AudioObjectType, AvcConfig, ChannelConfig, FourCC, MediaConfig, Mp4Config, Mp4Sample, Mp4Writer, SampleFreqIndex,
    TrackConfig, TrackType,
};
use openh264::encoder::{BitRate as VideoBitRate, Encoder as VideoEncoder, EncoderConfig, FrameRate};
use openh264::formats::{RgbSliceU8, YUVBuffer};
use openh264::{nal_units, OpenH264API};

pub const FPS: u32 = 24;

const NAL_IDR: u8 = 5;
const NAL_SPS: u8 = 7;
const NAL_PPS: u8 = 8;
const NAL_AUD: u8 = 9;

/// The sound of a clip that came with it: interleaved 16-bit samples at 32 kHz, mono or stereo.
#[derive(Clone, Copy)]
pub struct Sound<'a> {
    pub samples: &'a [i16],
    pub sample_rate: u32,
    pub channels: u16,
}

/// One encoded picture: length-prefixed NAL units, as MP4 stores them.
struct Picture {
    sync: bool,
    bytes: Vec<u8>,
}

struct Aac {
    frames: Vec<Vec<u8>>,
    frame_len: usize,
}

/// Turns interleaved 16-bit samples at 32 kHz into raw AAC-LC frames, silently padded at the end.
fn encode_aac(sound: Sound) -> Result<(Aac, (u32, u16)), Box<dyn std::error::Error>> {
    if sound.sample_rate != 32_000 {
        return Err(format!("the AAC track is written at 32 kHz, not {} Hz", sound.sample_rate).into());
    }
    let mode = match sound.channels {
        1 => ChannelMode::Mono,
        2 => ChannelMode::Stereo,
        n => return Err(format!("the AAC track is written for mono or stereo, not {n} channels").into()),
    };
    let kbps = if sound.channels == 1 { 96_000 } else { 128_000 };
    let encoder = Encoder::new(EncoderParams {
        bit_rate: BitRate::Cbr(kbps),
        sample_rate: sound.sample_rate,
        transport: Transport::Raw,
        channels: mode,
        audio_object_type: FdkObjectType::Mpeg4LowComplexity,
    })
    .map_err(|e| format!("the AAC encoder could not start: {e}"))?;
    let info = encoder.info().map_err(|e| format!("the AAC encoder gave no settings: {e}"))?;
    let frame_len = info.frameLength as usize;
    let channels = sound.channels as usize;
    let total = sound.samples.len() / channels;
    // Two more frames of silence let the encoder hand out what it held back.
    let count = total.div_ceil(frame_len) + 2;
    let mut frames = Vec::with_capacity(count);
    let mut output = vec![0u8; 8192];
    let mut input = vec![0i16; frame_len * channels];
    for f in 0..count {
        for i in 0..frame_len {
            let at = (f * frame_len + i) * channels;
            for c in 0..channels {
                input[i * channels + c] = sound.samples.get(at + c).copied().unwrap_or(0);
            }
        }
        let made = encoder.encode(&input, &mut output).map_err(|e| format!("the AAC encoder failed: {e}"))?;
        if made.output_size > 0 {
            frames.push(output[..made.output_size].to_vec());
        }
    }
    Ok((Aac { frames, frame_len }, (sound.sample_rate, sound.channels)))
}

/// Writes `frames` (RGB, `width * height * 3` bytes each) to `path`, without sound.
pub fn write(path: &Path, width: usize, height: usize, frames: &[Vec<u8>]) -> Result<(), Box<dyn std::error::Error>> {
    write_clip(path, width, height, frames, None)
}

/// Writes `frames` to `path`, with an AAC track when `sound` is given.
pub fn write_clip(path: &Path, width: usize, height: usize, frames: &[Vec<u8>], sound: Option<Sound>) -> Result<(), Box<dyn std::error::Error>> {
    if width % 2 != 0 || height % 2 != 0 {
        return Err("H.264 needs an even width and height".into());
    }
    if frames.is_empty() {
        return Err("there are no frames to write".into());
    }
    let pixels = (width * height) as f64;
    let config = EncoderConfig::new()
        .bitrate(VideoBitRate::from_bps((pixels * FPS as f64 * 0.3) as u32))
        .max_frame_rate(FrameRate::from_hz(FPS as f32));
    let mut encoder = VideoEncoder::with_api_config(OpenH264API::from_source(), config)?;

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

    let audio = match sound {
        Some(sound) => Some(encode_aac(sound)?),
        None => None,
    };

    let file = BufWriter::new(File::create(path)?);
    let brands = [*b"isom", *b"iso2", *b"avc1", *b"mp41"].map(FourCC::from);
    let mut writer = Mp4Writer::write_start(file, &Mp4Config { major_brand: brands[0], minor_version: 512, compatible_brands: brands.to_vec(), timescale: FPS })?;
    writer.add_track(&TrackConfig {
        track_type: TrackType::Video,
        timescale: FPS,
        language: "und".into(),
        media_conf: MediaConfig::AvcConfig(AvcConfig { width: width as u16, height: height as u16, seq_param_set: sps, pic_param_set: pps }),
    })?;
    if let Some((_, (sample_rate, channels))) = &audio {
        writer.add_track(&TrackConfig {
            track_type: TrackType::Audio,
            timescale: *sample_rate,
            language: "und".into(),
            media_conf: MediaConfig::AacConfig(AacConfig {
                // Matches the encoder above: CBR 128 kbps for stereo, 96 for mono.
                bitrate: if *channels == 1 { 96_000 } else { 128_000 },
                profile: AudioObjectType::AacLowComplexity,
                freq_index: SampleFreqIndex::Freq32000,
                chan_conf: if *channels == 1 { ChannelConfig::Mono } else { ChannelConfig::Stereo },
            }),
        })?;
    }
    for (i, picture) in pictures.into_iter().enumerate() {
        writer.write_sample(
            1,
            &Mp4Sample { start_time: i as u64, duration: 1, rendering_offset: 0, is_sync: picture.sync, bytes: picture.bytes.into() },
        )?;
    }
    if let Some((aac, _)) = audio {
        let step = aac.frame_len;
        for (i, bytes) in aac.frames.into_iter().enumerate() {
            writer.write_sample(
                2,
                &Mp4Sample { start_time: i as u64 * step as u64, duration: step as u32, rendering_offset: 0, is_sync: true, bytes: bytes.into() },
            )?;
        }
    }
    writer.write_end()?;
    Ok(())
}


