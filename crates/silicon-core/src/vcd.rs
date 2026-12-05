use crate::switch_sim::LogicVal;
use std::fmt::Write as _;

/// IEEE 1364 VCD (Value Change Dump) waveform writer.
pub struct VcdWriter {
    signals: Vec<(String, usize, String)>,
    header: String,
    body: String,
    last_vals: Vec<Vec<LogicVal>>,
}

impl VcdWriter {
    pub fn new(timescale: &str, top_module: &str) -> Self {
        let mut header = String::new();
        let _ = writeln!(header, "$version ce-silicon 0.2.0 $end");
        let _ = writeln!(header, "$timescale {timescale} $end");
        let _ = writeln!(header, "$scope module {top_module} $end");
        Self {
            signals: Vec::new(),
            header,
            body: String::new(),
            last_vals: Vec::new(),
        }
    }

    pub fn add_signal(&mut self, name: &str, width: usize) -> usize {
        let idx = self.signals.len();
        let code = encode_vcd_id(idx);
        let _ = writeln!(self.header, "$var wire {width} {code} {name} $end");
        self.signals.push((name.to_string(), width, code));
        self.last_vals.push(vec![LogicVal::X; width]);
        idx
    }

    pub fn begin_dump(&mut self) {
        let _ = writeln!(self.header, "$upscope $end");
        let _ = writeln!(self.header, "$enddefinitions $end");
    }

    pub fn timestamp(&mut self, t: u64) {
        let _ = writeln!(self.body, "#{t}");
    }

    pub fn record_u64(&mut self, sig_idx: usize, val: u64) {
        let width = self.signals[sig_idx].1;
        let bits: Vec<LogicVal> = (0..width)
            .map(|i| LogicVal::from_bool(((val >> i) & 1) != 0))
            .collect();
        if self.last_vals[sig_idx] == bits {
            return;
        }
        self.last_vals[sig_idx] = bits.clone();
        let code = &self.signals[sig_idx].2;
        if width == 1 {
            let _ = writeln!(self.body, "{}{}", bits[0].as_vcd_char(), code);
        } else {
            self.body.push('b');
            for &b in bits.iter().rev() {
                self.body.push(b.as_vcd_char());
            }
            let _ = writeln!(self.body, " {code}");
        }
    }

    pub fn finish(self) -> String {
        let mut out = self.header;
        out.push_str(&self.body);
        out
    }
}

fn encode_vcd_id(mut n: usize) -> String {
    let mut s = String::new();
    loop {
        let c = (33 + (n % 94)) as u8 as char;
        s.push(c);
        if n < 94 {
            break;
        }
        n = n / 94 - 1;
    }
    s
}
