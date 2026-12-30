// transcribe20 MODEL FILE.wav [THREADS] [BEAM]: the reference for tinyasr-blood's `transcribe`.
// 16 kHz mono s16 WAV, cut into 20 s pieces; each piece: Model::encode_audio + Model::search (beam 4 default, lang 0),
// then text::words, cap after a sentence end, text::balance_quotes; a full stop at the very end if none.
// Prints one line per piece; timings on stderr.
use std::time::Instant;
use tinyasr::text;

fn wav(b: &[u8]) -> Vec<f32> {
    assert!(&b[0..4] == b"RIFF" && &b[8..12] == b"WAVE", "not a RIFF/WAVE file");
    let mut p = 12;
    let (mut fmt_ok, mut data) = (false, None);
    while p + 8 <= b.len() {
        let id = &b[p..p + 4];
        let n = u32::from_le_bytes(b[p + 4..p + 8].try_into().unwrap()) as usize;
        let body = p + 8;
        let end = (body + n).min(b.len());
        if id == b"fmt " {
            let tag = u16::from_le_bytes([b[body], b[body + 1]]);
            let ch = u16::from_le_bytes([b[body + 2], b[body + 3]]);
            let sr = u32::from_le_bytes(b[body + 4..body + 8].try_into().unwrap());
            let bits = u16::from_le_bytes([b[body + 14], b[body + 15]]);
            assert!((tag == 1 || tag == 0xfffe) && ch == 1 && sr == 16000 && bits == 16, "need 16 kHz mono 16-bit PCM");
            fmt_ok = true;
        } else if id == b"data" {
            data = Some(&b[body..end]);
            break;
        }
        p = body + n + (n & 1);
    }
    assert!(fmt_ok, "no fmt chunk");
    data.expect("no data chunk").chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t0 = Instant::now();
    let m = tinyasr::model::Model::from_file(std::path::Path::new(&a[1])).unwrap();
    let x = wav(&std::fs::read(&a[2]).unwrap());
    let th: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(1);
    let beam: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(4);
    let ex = (th > 1).then(|| std::sync::Arc::new(tinyasr::par::Exec::Pool(tinyasr::par::Pool::new(th))));
    let t_load = t0.elapsed().as_secs_f64();
    let lang = &m.langs[0];
    let (mut te, mut ts) = (0.0, 0.0);
    let mut ended = true;
    let mut lines: Vec<Vec<text::W>> = Vec::new();
    let mut dump: Vec<u8> = Vec::new();
    let mut ndump = 0u32;
    for (k, p) in x.chunks(16000 * 20).enumerate() {
        let s = Instant::now();
        let enc = tinyasr::par::enter(ex.as_ref(), || m.encode_audio(p, 0));
        te += s.elapsed().as_secs_f64();
        let Some((enc, n)) = enc else { continue };
        ndump += 1;
        dump.extend_from_slice(&(n as u32).to_le_bytes());
        for v in &enc { dump.extend_from_slice(&v.to_le_bytes()); }
        let s = Instant::now();
        let tk = tinyasr::par::enter(ex.as_ref(), || m.search(&enc, n, 0, beam, false, None));
        ts += s.elapsed().as_secs_f64();
        let mut ws = text::words(&m.pieces, &tk, k as f64 * 20.0);
        if ws.is_empty() { continue; }
        let now_end = text::is_end(&ws[ws.len() - 1].w, lang);
        if ended { ws[0].w = text::cap(&ws[0].w); }
        ended = now_end;
        lines.push(text::balance_quotes(ws));
    }
    if let Some(w) = lines.last_mut().and_then(|l| l.last_mut()) {
        if !text::is_end(&w.w, lang) { w.w = format!("{}{}", text::trim_trail(&w.w, lang), text::end_mark(lang)); }
    }
    if let Ok(p) = std::env::var("DUMP_ENC") {
        let mut f = ndump.to_le_bytes().to_vec();
        f.extend_from_slice(&dump);
        std::fs::write(p, f).unwrap();
    }
    for l in &lines { println!("{}", l.iter().map(|w| w.w.as_str()).collect::<Vec<_>>().join(" ")); }
    eprintln!("load {:.3}s, encode {:.3}s, search {:.3}s, total {:.3}s ({th} threads, beam {beam})", t_load, te, ts, t0.elapsed().as_secs_f64());
}
