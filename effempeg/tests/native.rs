use effempeg::{decoder, encoder, format::Pixel, frame, Error, Packet, Result};

// Keep existing logging callbacks source-compatible with each platform's bindings.
#[cfg(target_os = "macos")]
type LogArgs = *mut effempeg::ffi::__va_list_tag;
#[cfg(windows)]
type LogArgs = effempeg::ffi::va_list;

const _: unsafe extern "C" fn(*mut libc::c_void, libc::c_int, *const libc::c_char, LogArgs) =
    effempeg::ffi::av_log_default_callback;

fn video_encoder(name: &str, format: Pixel) -> Result<encoder::video::Video> {
    let codec = encoder::find_by_name(name).ok_or(Error::EncoderNotFound)?;
    let mut video = encoder::Encoder::new(codec)?.video()?;
    video.set_width(320);
    video.set_height(240);
    video.set_format(format);
    video.set_time_base(Some((1, 30)));
    video.set_frame_rate(Some((30, 1)));
    video.set_bit_rate(1_000_000);
    Ok(video)
}

fn encode_frame(name: &str, format: Pixel) -> Result<Packet> {
    let mut encoder = video_encoder(name, format)?.open()?;
    let mut input = frame::Video::new(format, 320, 240);
    for plane in 0..input.planes() {
        input
            .data_mut(plane)
            .fill(if plane == 0 { 64 } else { 128 });
    }
    input.set_pts(Some(0));
    input.set_duration(Some(1));
    encoder.send_frame(&input)?;
    encoder.send_eof()?;
    let mut packet = Packet::empty();
    encoder.receive_packet(&mut packet)?;
    assert!(packet.size() > 0);
    Ok(packet)
}

#[test]
fn round_trip_video() -> Result<()> {
    let packet = encode_frame("mpeg4", Pixel::YUV420P)?;
    let codec = decoder::find_by_name("mpeg4").ok_or(Error::DecoderNotFound)?;
    let mut decoder = decoder::Decoder::new(codec)?.video()?;
    decoder.send_packet(&packet)?;
    decoder.send_eof()?;
    let mut output = frame::Video::empty();
    decoder.receive_frame(&mut output)?;
    assert_eq!((output.width(), output.height()), (320, 240));
    assert_eq!(output.data(0)[0], 64);
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn videotoolbox_encoders_are_registered() {
    for name in ["h264_videotoolbox", "hevc_videotoolbox"] {
        assert!(encoder::find_by_name(name).is_some(), "Missing {name}");
    }
}

#[cfg(windows)]
#[test]
fn failed_mf_opens_preserve_callers_com_apartment() -> Result<()> {
    use std::ptr::null_mut;

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(reserved: *mut std::ffi::c_void, mode: u32) -> i32;
        fn CoUninitialize();
    }

    // FFmpeg asks for MTA, so a caller-owned STA forces RPC_E_CHANGED_MODE
    // before an IMFTransform exists, regardless of available hardware.
    const STA: u32 = 2;
    unsafe { assert_eq!(CoInitializeEx(null_mut(), STA), 0) };
    for _ in 0..4 {
        match video_encoder("h264_mf", Pixel::NV12)?.open() {
            Err(Error::Io(e)) => assert_eq!(e.raw_os_error(), Some(libc::EINVAL)),
            Err(other) => return Err(other),
            Ok(_) => panic!("MF unexpectedly accepted an STA"),
        }
        // S_FALSE means the original STA is still initialized. S_OK here
        // means the failed open tore down the caller's COM apartment.
        unsafe {
            assert_eq!(CoInitializeEx(null_mut(), STA), 1);
            CoUninitialize();
        }
    }
    unsafe { CoUninitialize() };

    // Try hardware first as a real caller would. On a headless runner this
    // exercises the failed transform lookup *after* successful MFStartup.
    const MTA: u32 = 0;
    unsafe { assert_eq!(CoInitializeEx(null_mut(), MTA), 0) };
    assert!(encoder::find_by_name("hevc_mf").is_some());
    for _ in 0..2 {
        let mut options = effempeg::Dictionary::new();
        options.set("hw_encoding", "1");
        match video_encoder("h264_mf", Pixel::NV12)?.open_with(options) {
            Ok(encoder) => drop(encoder),
            Err(Error::Io(e)) if e.raw_os_error() == Some(libc::ENOSYS) => {
                eprintln!("No hardware transform available, retrying in software");
            }
            Err(other) => return Err(other),
        }
        unsafe {
            assert_eq!(CoInitializeEx(null_mut(), MTA), 1);
            CoUninitialize();
        }
        encode_frame("h264_mf", Pixel::NV12)?;
    }
    unsafe { CoUninitialize() };

    // A leaked MTA reference would prevent switching back to STA.
    unsafe {
        assert_eq!(CoInitializeEx(null_mut(), STA), 0);
        CoUninitialize();
    }
    Ok(())
}
