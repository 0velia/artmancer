//! Writes a clip as an H.264 MP4 with OpenH264, which is compiled into the app, so
//! nothing has to be installed. Sound, when there is some, is 32 kHz stereo 16-bit PCM and
//! becomes an AAC track written with libfdk-aac, also compiled in. Frames are RGB bytes,
//! one picture each, at 24 fps.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use fdk_aac::enc::{AudioObjectType as FdkObjectType, BitRate, ChannelMode, Encoder, EncoderParams, Transport};
use mp4::{
    AacConfig, AudioObjectType, AvcConfig, ChannelConfig, FourCC, MediaConfig, Mp4Config, Mp4Reader, Mp4Sample, Mp4Writer,
    SampleFreqIndex, TrackConfig, TrackType,
};
use openh264::decoder::{DecodedYUV, Decoder as VideoDecoder, DecoderConfig as VideoDecoderConfig};
use openh264::encoder::{BitRate as VideoBitRate, Encoder as VideoEncoder, EncoderConfig, FrameRate};
use openh264::formats::{RgbSliceU8, YUVBuffer, YUVSource};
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

/// A clip read back from an MP4 file, such as one the app saved.
pub struct ReadClip {
    pub width: usize,
    pub height: usize,
    /// How many pictures there are.
    pub count: usize,
    /// Every picture, one after another, RGB, `width * height * 3` bytes each.
    pub frames: Vec<u8>,
    /// Sound, interleaved stereo 16-bit at 32 kHz, when the file has an audio track.
    pub audio: Option<Vec<i16>>,
}

/// A decoded picture as RGB bytes.
fn picture_rgb(yuv: &DecodedYUV, width: usize, height: usize) -> Result<Vec<u8>, String> {
    let (w, h) = yuv.dimensions();
    if (w, h) != (width, height) {
        return Err(format!("the video file's pictures are {w} x {h}, not {width} x {height}"));
    }
    let mut rgb = vec![0u8; width * height * 3];
    yuv.write_rgb8(&mut rgb);
    Ok(rgb)
}

/// The AudioSpecificConfig that stands in front of raw AAC frames, from what the file says.
fn audio_specific_config(profile: u8, freq_index: u8, channels: u8) -> [u8; 2] {
    [((profile & 0x1f) << 3) | ((freq_index >> 1) & 0x07), ((freq_index & 1) << 7) | ((channels & 0x0f) << 3)]
}

/// Reads a clip back from an MP4 written with H.264 pictures and, if there is one, an AAC
/// sound track, as [`write_clip`] makes them. The sound is decoded at 32 kHz and turned into
/// stereo, cut to the length of the pictures so that both loop together.
pub fn read_clip(path: &Path) -> Result<ReadClip, String> {
    let why = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let file = File::open(path).map_err(|e| why(&e))?;
    let size = file.metadata().map_err(|e| why(&e))?.len();
    let mut reader = Mp4Reader::read_header(BufReader::new(file), size).map_err(|e| why(&e))?;
    let (mut video, mut audio) = (None, None);
    for track in reader.tracks().values() {
        match track.track_type() {
            Ok(TrackType::Video) if video.is_none() => {
                let (id, width, height) = (track.track_id(), track.width() as usize, track.height() as usize);
                let (sps, pps) = (
                    track.sequence_parameter_set().map_err(|e| why(&e))?.to_vec(),
                    track.picture_parameter_set().map_err(|e| why(&e))?.to_vec(),
                );
                video = Some((id, width, height, sps, pps));
            }
            Ok(TrackType::Audio) if audio.is_none() => {
                let config = track
                    .trak
                    .mdia
                    .minf
                    .stbl
                    .stsd
                    .mp4a
                    .as_ref()
                    .and_then(|m| m.esds.as_ref())
                    .map(|e| &e.es_desc.dec_config.dec_specific)
                    .map(|d| audio_specific_config(d.profile, d.freq_index, d.chan_conf));
                audio = Some((track.track_id(), config));
            }
            _ => {}
        }
    }
    let Some((video_id, width, height, sps, pps)) = video else {
        return Err(format!("{} has no H.264 pictures", path.display()));
    };
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err(format!("{} has an unsupported picture size, {width} x {height}", path.display()));
    }

    // The pictures. In the MP4 each unit has a four-byte length in front; OpenH264 wants them
    // with start codes, and the parameter sets before the first one and before each key one.
    let count = reader.sample_count(video_id).map_err(|e| why(&e))?;
    let config = VideoDecoderConfig::new().debug(false);
    let mut decoder = VideoDecoder::with_api_config(OpenH264API::from_source(), config).map_err(|e| why(&e))?;
    let mut frames: Vec<u8> = Vec::with_capacity(count as usize * width * height * 3);
    let mut pictures = 0usize;
    let start_code = |packet: &mut Vec<u8>, nal: &[u8]| {
        packet.extend_from_slice(&[0, 0, 0, 1]);
        packet.extend_from_slice(nal);
    };
    for id in 1..=count {
        let Some(sample) = reader.read_sample(video_id, id).map_err(|e| why(&e))? else { continue };
        let mut packet = Vec::with_capacity(sample.bytes.len() + sps.len() + pps.len() + 16);
        if id == 1 || sample.is_sync {
            start_code(&mut packet, &sps);
            start_code(&mut packet, &pps);
        }
        let bytes: &[u8] = &sample.bytes;
        let mut at = 0usize;
        while at + 4 <= bytes.len() {
            let len = u32::from_be_bytes(bytes[at..at + 4].try_into().expect("four bytes")) as usize;
            at += 4;
            if len == 0 || at + len > bytes.len() {
                return Err(format!("{} has a damaged picture (number {id})", path.display()));
            }
            start_code(&mut packet, &bytes[at..at + len]);
            at += len;
        }
        match decoder.decode(&packet) {
            Ok(Some(yuv)) => {
                frames.extend_from_slice(&picture_rgb(&yuv, width, height)?);
                pictures += 1;
            }
            Ok(None) => {}
            Err(e) => return Err(format!("{}: picture {id} could not be decoded: {e}", path.display())),
        }
    }
    let rest = decoder.flush_remaining().map_err(|e| format!("{}: {e}", path.display()))?;
    for yuv in &rest {
        frames.extend_from_slice(&picture_rgb(yuv, width, height)?);
        pictures += 1;
    }
    if pictures == 0 {
        return Err(format!("{} has no pictures that could be decoded", path.display()));
    }

    // The sound, when there is some.
    let mut sound: Option<Vec<i16>> = None;
    if let Some((track_id, config)) = audio {
        let config = config.ok_or_else(|| format!("{} has a sound track without its settings", path.display()))?;
        let mut decoder = fdk_aac::dec::Decoder::new(fdk_aac::dec::Transport::Raw);
        decoder.config_raw(&config).map_err(|e| format!("{}: the sound track could not be decoded: {e}", path.display()))?;
        let count = reader.sample_count(track_id).map_err(|e| why(&e))?;
        let mut pcm: Vec<i16> = Vec::new();
        let mut out = vec![0i16; 4096 * 2];
        for id in 1..=count {
            let Some(sample) = reader.read_sample(track_id, id).map_err(|e| why(&e))? else { continue };
            let mut data: &[u8] = &sample.bytes;
            while !data.is_empty() {
                let used = decoder.fill(data).map_err(|e| format!("{}: the sound track could not be decoded: {e}", path.display()))?;
                if used == 0 {
                    // Whatever is left fits no frame. Nothing more to add.
                    break;
                }
                data = &data[used..];
                loop {
                    match decoder.decode_frame(&mut out) {
                        Ok(()) => {
                            let info = decoder.stream_info();
                            let channels = info.numChannels as usize;
                            let per = info.frameSize as usize;
                            let total = channels * per;
                            if total == 0 || total > out.len() {
                                break;
                            }
                            match channels {
                                1 => pcm.extend(out[..total].iter().flat_map(|&s| [s, s])),
                                2 => pcm.extend_from_slice(&out[..total]),
                                n => return Err(format!("{} has {n} sound channels; only mono and stereo are read", path.display())),
                            }
                        }
                        Err(e) if e == fdk_aac::dec::DecoderError::NOT_ENOUGH_BITS => break,
                        Err(e) => return Err(format!("{}: the sound track could not be decoded: {e}", path.display())),
                    }
                }
            }
        }
        // The AAC track is a little longer than the pictures, from padding. Cut it to them.
        let long = pictures * (32_000 / FPS as usize) * 2;
        pcm.truncate(long.min(pcm.len()));
        if !pcm.is_empty() {
            sound = Some(pcm);
        }
    }
    Ok(ReadClip { width, height, count: pictures, frames, audio: sound })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_written_clip_reads_back_with_its_pictures_and_sound() {
        let dir = std::env::temp_dir().join(format!("mp4-read-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("clip.mp4");
        let (w, h) = (64usize, 48usize);
        let colours = [[220u8, 40, 30], [30, 200, 60], [40, 60, 220]];
        let frames: Vec<Vec<u8>> = colours.iter().map(|c| c.iter().copied().cycle().take(w * h * 3).collect()).collect();
        // A tone of 0.2 full scale, stereo, a little longer than the pictures.
        let samples: Vec<i16> = (0..4000).flat_map(|i| {
            let v = (i as f32 * 440.0 / 32_000.0 * std::f32::consts::TAU).sin() * 0.2;
            let s = (v * 32767.0) as i16;
            [s, s]
        }).collect();
        write_clip(&file, w, h, &frames, Some(Sound { samples: &samples, sample_rate: 32_000, channels: 2 })).unwrap();
        let read = read_clip(&file).unwrap();
        assert_eq!((read.width, read.height, read.count), (w, h, frames.len()));
        assert_eq!(read.frames.len(), w * h * 3 * frames.len());
        let per = w * h * 3;
        for (i, want) in frames.iter().enumerate() {
            let got = &read.frames[i * per..(i + 1) * per];
            let avg = |f: &[u8]| (0..3).map(|c| f.iter().skip(c).step_by(3).map(|&v| v as i64).sum::<i64>() / (w * h) as i64).collect::<Vec<_>>();
            let (a, b) = (avg(got), avg(want));
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() < 24, "frame {i}: {a:?} vs {b:?}");
            }
        }
        let audio = read.audio.expect("sound");
        assert!(audio.len() >= 3 * (32_000 / 24) * 2 - 2 && audio.len() <= 3 * (32_000 / 24) * 2, "{}", audio.len());
        let peak = audio.iter().map(|&s| s.abs()).max().unwrap();
        assert!(peak > 3000, "the sound came back silent ({peak})");
        let _ = std::fs::remove_dir_all(&dir);
    }
}


