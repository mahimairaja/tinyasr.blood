// zero clock: every re-decode counts as instant (deterministic).
// livetx MODEL VAD FILE.wav [THREADS] [CHUNK_MS]: a live Session over a WAV, fed in chunks, no clock (deterministic).
// Prints "C <words>" per Commit and the number of Partial events. TA_SKIP_STREAM=1: second pass only.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut m = tinyasr::Models::load_file(&a[1], &a[2]).unwrap();
    m.set_threads(a.get(4).and_then(|v| v.parse().ok()).unwrap_or(1));
    let ms: usize = a.get(5).and_then(|v| v.parse().ok()).unwrap_or(320);
    let b = std::fs::read(&a[3]).unwrap();
    let x: Vec<f32> = b[44..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect();
    let t0 = std::time::Instant::now();
    let mut s = tinyasr::Session::new(&m, "en", { let mut o = tinyasr::Options::default(); o.clock = Some(Box::new(|| 0.0)); o }).unwrap();
    let (mut np, mut ne) = (0, 0);
    let mut show = |ev: Vec<tinyasr::Event>| for e in ev {
        match e {
            tinyasr::Event::Commit(ws) => println!("C {}", ws.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")),
            tinyasr::Event::Partial { open, .. } => { np += 1; if std::env::var("TA_PARTIALS").is_ok() { println!("P {}", open.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")) } }
            tinyasr::Event::Eou { at, p } => { ne += 1; eprintln!("eou {at:.2} {p:.4}") }
            _ => {}
        }
    };
    for c in x.chunks(16 * ms) { show(s.push(c)); }
    show(s.finish());
    eprintln!("{np} partials, {ne} eou, {:.3}s", t0.elapsed().as_secs_f64());
}
