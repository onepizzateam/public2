use futures_util::StreamExt;
use moss_tts_nano::MossTtsNano;
use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

const SAMPLE_RATE: u32 = 48_000;
const CHANNELS: u16 = 2;
const MAX_SAMPLES: usize = SAMPLE_RATE as usize * CHANNELS as usize * 45;

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let (models, jobs) = if args.first().is_some_and(|arg| arg == Path::new("--batch")) {
        let [_, models, jobs @ ..] = args.as_slice() else {
            return Err("Missing model root.".into());
        };
        (models, jobs)
    } else if let [models, jobs @ ..] = args.as_slice() {
        if jobs.len() != 3 {
            return Err(
                "Usage: audionow-moss-worker <model-root> <reference.wav> <text.txt> <output.wav>"
                    .into(),
            );
        }
        (models, jobs)
    } else {
        return Err(
            "Usage: audionow-moss-worker <model-root> <reference.wav> <text.txt> <output.wav>"
                .into(),
        );
    };
    if jobs.is_empty() || jobs.len() > 48 || jobs.len() % 3 != 0 {
        return Err("Batch requires 1–16 reference/text/output triples.".into());
    }
    // Validate every text before loading models or writing any output.
    let texts = jobs
        .chunks_exact(3)
        .map(|job| read_text(&job[1]))
        .collect::<Result<Vec<_>, _>>()?;
    let launch = Instant::now();
    let mut model = MossTtsNano::builder()
        .model_dir(models.join("MOSS-TTS-Nano-100M-ONNX"))
        .codec_dir(models.join("MOSS-Audio-Tokenizer-Nano-ONNX"))
        .prompt_audio_path(&jobs[0])
        .seed(1234)
        .sample_mode("fixed")
        .build()
        .await?;
    let mut loaded_reference = &jobs[0];
    for (index, (job, text)) in jobs.chunks_exact(3).zip(&texts).enumerate() {
        let start = if index == 0 { launch } else { Instant::now() };
        if &job[0] != loaded_reference {
            model.set_prompt_audio(&job[0]).await?;
            loaded_reference = &job[0];
        }
        render(&mut model, text, &job[2], start).await?;
    }
    Ok(())
}

fn read_text(text_file: &Path) -> Result<String, Box<dyn Error>> {
    if fs::metadata(text_file)?.len() > 2400 {
        return Err("Preview text file is too large.".into());
    }
    let text = fs::read_to_string(text_file)?;
    let text = text.trim();
    if text.is_empty() || text.chars().count() > 400 {
        return Err("Preview text must contain 1–400 characters.".into());
    }
    Ok(text.to_owned())
}

async fn render(
    model: &mut MossTtsNano,
    text: &str,
    output: &Path,
    start: Instant,
) -> Result<(), Box<dyn Error>> {
    let setup_ms = start.elapsed().as_millis();
    let mut stream = model.synth_stream(text);
    let mut audio = Vec::new();
    let mut first_audio_ms = None;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if chunk.is_empty() {
            continue;
        }
        first_audio_ms.get_or_insert_with(|| start.elapsed().as_millis());
        if audio.len() + chunk.len() > MAX_SAMPLES {
            return Err("The engine exceeded the preview audio limit.".into());
        }
        audio.extend(chunk);
    }
    if audio.is_empty()
        || audio.len() % CHANNELS as usize != 0
        || audio.iter().any(|x| !x.is_finite())
    {
        return Err("The engine returned invalid audio.".into());
    }
    let generated_frames = audio.len() / CHANNELS as usize;
    let spec = hound::WavSpec {
        channels: CHANNELS,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?;
    let mut wav = hound::WavWriter::new(std::io::BufWriter::new(file), spec)?;
    for sample in audio {
        wav.write_sample((sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16)?;
    }
    wav.finalize()?;
    println!(
        "setup_ms={setup_ms} first_audio_ms={} elapsed_ms={} audio_frames={generated_frames} sample_rate={SAMPLE_RATE}",
        first_audio_ms.unwrap_or_default(),
        start.elapsed().as_millis()
    );
    Ok(())
}
