//! Чтение `compact_lm.npz` напрямую из Rust — без материализации массивов в Python.
//!
//! `np.savez` пишет zip без сжатия (STORED), поэтому файл достаточно один раз отобразить в
//! память: массивы n-грамм читаются прямо из отображения. Это убирает и время загрузки
//! (268 МБ больше никто не копирует), и резидентную память (страницы файловые, общие между
//! процессами и вытесняемые под давлением).
//!
//! Разбирается ровно столько формата, сколько нужно: центральный каталог zip (включая zip64,
//! который numpy включает принудительно) и заголовок .npy версий 1.x/2.x.

use std::fs::File;
use std::sync::Arc;

use memmap2::Mmap;

pub struct Npz {
    map: Arc<Mmap>,
    entries: Vec<(String, usize, usize)>, // имя, смещение данных, длина данных в байтах
}

/// Колонка чисел внутри отображения: смещение в байтах + число элементов.
/// Чтения невыровненные — на x86 это тот же одиночный load, а гарантий выравнивания
/// внутри zip-архива нет.
#[derive(Clone)]
pub struct Col {
    map: Arc<Mmap>,
    off: usize,
    len: usize,
}

impl Col {
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn u64_at(&self, i: usize) -> u64 {
        let p = self.off + i * 8;
        let b: [u8; 8] = self.map[p..p + 8].try_into().unwrap();
        u64::from_le_bytes(b)
    }

    #[inline(always)]
    pub fn f32_at(&self, i: usize) -> f32 {
        let p = self.off + i * 4;
        let b: [u8; 4] = self.map[p..p + 4].try_into().unwrap();
        f32::from_le_bytes(b)
    }
}

fn rd_u16(b: &[u8], i: usize) -> usize {
    u16::from_le_bytes([b[i], b[i + 1]]) as usize
}

fn rd_u32(b: &[u8], i: usize) -> usize {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize
}

fn rd_u64(b: &[u8], i: usize) -> usize {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap()) as usize
}

fn checked(buf: &[u8], start: usize, len: usize) -> Result<(), String> {
    if start > buf.len() || len > buf.len() - start {
        return Err("truncated NPZ or invalid offset".into());
    }
    Ok(())
}

// ZIP uses the reflected IEEE CRC-32. Process eight bytes at once directly
// from the mapping, without allocating or copying whole array members.
const fn crc_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut x = i as u32;
        let mut j = 0;
        while j < 64 {
            x = (x >> 1) ^ (0xedb88320 & (0u32.wrapping_sub(x & 1)));
            if j % 8 == 7 {
                tables[j / 8][i] = x;
            }
            j += 1;
        }
        i += 1;
    }
    tables
}

fn crc32(data: &[u8]) -> u32 {
    static T: [[u32; 256]; 8] = crc_tables();
    let mut state = !0u32;
    let mut chunks = data.chunks_exact(8);
    for b in &mut chunks {
        let low = state.to_le_bytes();
        state = T[7][(b[0] ^ low[0]) as usize]
            ^ T[6][(b[1] ^ low[1]) as usize]
            ^ T[5][(b[2] ^ low[2]) as usize]
            ^ T[4][(b[3] ^ low[3]) as usize]
            ^ T[3][b[4] as usize]
            ^ T[2][b[5] as usize]
            ^ T[1][b[6] as usize]
            ^ T[0][b[7] as usize];
    }
    for &b in chunks.remainder() {
        state = (state >> 8) ^ T[0][(state as u8 ^ b) as usize];
    }
    !state
}

impl Npz {
    pub fn open(path: &str) -> Result<Npz, String> {
        let file = File::open(path).map_err(|e| format!("не открыть {path}: {e}"))?;
        // SAFETY: callers must keep the mapped weight file immutable for its entire lifetime.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap {path}: {e}"))?;
        let buf: &[u8] = &map;

        // ── конец центрального каталога
        let eocd = {
            let n = buf.len();
            let from = n.saturating_sub(66_000);
            (from..n.saturating_sub(21))
                .rev()
                .find(|&i| &buf[i..i + 4] == b"PK\x05\x06")
                .ok_or("не найден конец центрального каталога zip")?
        };
        let mut n_entries = rd_u16(buf, eocd + 10);
        let mut cd_off = rd_u32(buf, eocd + 16);
        if n_entries == 0xFFFF || cd_off == 0xFFFF_FFFF {
            // zip64: локатор лежит прямо перед EOCD
            let loc = eocd.checked_sub(20).ok_or("нет локатора zip64")?;
            if &buf[loc..loc + 4] != b"PK\x06\x07" {
                return Err("ожидался локатор zip64".into());
            }
            let z64 = rd_u64(buf, loc + 8);
            checked(buf, z64, 56)?;
            if &buf[z64..z64 + 4] != b"PK\x06\x06" {
                return Err("ожидалась запись zip64".into());
            }
            n_entries = rd_u64(buf, z64 + 32);
            cd_off = rd_u64(buf, z64 + 48);
        }

        // ── записи каталога
        if n_entries > buf.len().saturating_sub(cd_off) / 46 {
            return Err("invalid ZIP entry count".into());
        }
        let mut entries = Vec::new();
        let mut p = cd_off;
        for _ in 0..n_entries {
            checked(buf, p, 46)?;
            if &buf[p..p + 4] != b"PK\x01\x02" {
                return Err("повреждён центральный каталог".into());
            }
            let method = rd_u16(buf, p + 10);
            let mut comp_size = rd_u32(buf, p + 20);
            let name_len = rd_u16(buf, p + 28);
            let extra_len = rd_u16(buf, p + 30);
            let comment_len = rd_u16(buf, p + 32);
            let mut local_off = rd_u32(buf, p + 42);
            checked(buf, p + 46, name_len + extra_len + comment_len)?;
            let name = String::from_utf8_lossy(&buf[p + 46..p + 46 + name_len]).into_owned();

            // zip64-поля вынесены в extra (numpy пишет с force_zip64)
            if comp_size == 0xFFFF_FFFF || local_off == 0xFFFF_FFFF {
                let ex_start = p + 46 + name_len;
                let mut q = ex_start;
                let ex_end = ex_start + extra_len;
                while q + 4 <= ex_end {
                    let id = rd_u16(buf, q);
                    let sz = rd_u16(buf, q + 2);
                    let end = q + 4 + sz;
                    if end > ex_end {
                        return Err("invalid ZIP64 extra field".into());
                    }
                    if id == 0x0001 {
                        let mut r = q + 4;
                        if rd_u32(buf, p + 24) == 0xFFFF_FFFF {
                            r += 8; // несжатый размер
                        }
                        if comp_size == 0xFFFF_FFFF {
                            checked(&buf[..end], r, 8)?;
                            comp_size = rd_u64(buf, r);
                            r += 8;
                        }
                        if local_off == 0xFFFF_FFFF {
                            checked(&buf[..end], r, 8)?;
                            local_off = rd_u64(buf, r);
                        }
                        break;
                    }
                    q += 4 + sz;
                }
            }
            if method != 0 {
                return Err(format!(
                    "{name}: архив со сжатием, нужен npz без компрессии"
                ));
            }

            // данные лежат после локального заголовка (его длины полей свои)
            checked(buf, local_off, 30)?;
            if &buf[local_off..local_off + 4] != b"PK\x03\x04" {
                return Err(format!("{name}: повреждён локальный заголовок"));
            }
            let l_name = rd_u16(buf, local_off + 26);
            let l_extra = rd_u16(buf, local_off + 28);
            let data_off = local_off + 30 + l_name + l_extra;
            checked(&buf[..cd_off], data_off, comp_size)?;
            if crc32(&buf[data_off..data_off + comp_size]) != rd_u32(buf, p + 16) as u32 {
                return Err(format!("{name}: NPZ CRC32 mismatch"));
            }
            if entries.iter().any(|(key, _, _)| key == &name) {
                return Err("duplicate NPZ entry".into());
            }
            entries.push((name, data_off, comp_size));
            p += 46 + name_len + extra_len + comment_len;
        }

        Ok(Npz {
            map: Arc::new(map),
            entries,
        })
    }

    /// Колонка по имени массива (`"k1"` → запись `k1.npy`) с проверкой типа элемента.
    pub fn col(&self, name: &str, dtype: &str) -> Result<Col, String> {
        let want = format!("{name}.npy");
        let (_, off, len) = self
            .entries
            .iter()
            .find(|(n, _, _)| *n == want)
            .ok_or_else(|| format!("в архиве нет {want}"))?;
        let buf = &self.map[..off + len];
        checked(buf, *off, 10)?;
        if &buf[*off..*off + 6] != b"\x93NUMPY" {
            return Err(format!("{want}: это не .npy"));
        }
        let major = buf[*off + 6];
        let (hdr_len, hdr_at) = if major == 1 {
            (rd_u16(buf, *off + 8), *off + 10)
        } else {
            checked(buf, *off, 12)?;
            (rd_u32(buf, *off + 8), *off + 12)
        };
        checked(buf, hdr_at, hdr_len)?;
        let header = String::from_utf8_lossy(&buf[hdr_at..hdr_at + hdr_len]).into_owned();
        if !header.contains(&format!("'{dtype}'")) {
            return Err(format!(
                "{want}: ожидался dtype {dtype}, заголовок: {header}"
            ));
        }
        if header.contains("'fortran_order': True") {
            return Err(format!("{want}: fortran_order не поддерживается"));
        }
        let elem = if dtype.ends_with('8') { 8 } else { 4 };
        let data_off = hdr_at + hdr_len;
        let n_bytes = *len - (data_off - *off);
        let count = header
            .split_once("'shape':")
            .and_then(|(_, tail)| tail.split_once('('))
            .and_then(|(_, tail)| tail.split_once(')'))
            .and_then(|(shape, _)| shape.trim().strip_suffix(','))
            .and_then(|n| n.trim().parse::<usize>().ok());
        if n_bytes % elem != 0 || count != Some(n_bytes / elem) {
            return Err(format!("{want}: invalid array shape"));
        }
        Ok(Col {
            map: self.map.clone(),
            off: data_off,
            len: n_bytes / elem,
        })
    }
}

/// Словарь униграмм поверх отображённого `unigrams.txt`: сортируются только смещения строк,
/// сами слова не копируются.
pub struct MappedVocab {
    map: Arc<Mmap>,
    /// (начало, длина) слов, отсортированные по содержимому
    spans: Vec<(u32, u32)>,
}

impl MappedVocab {
    pub fn open(path: &str) -> Result<MappedVocab, String> {
        let file = File::open(path).map_err(|e| format!("не открыть {path}: {e}"))?;
        // SAFETY: см. Npz::open
        let map = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap {path}: {e}"))?;
        let buf: &[u8] = &map;

        if buf.len() > u32::MAX as usize || std::str::from_utf8(buf).is_err() {
            return Err("expected a UTF-8 vocabulary smaller than 4 GiB".into());
        }
        let mut spans: Vec<(u32, u32)> = Vec::new();
        let mut start = 0usize;
        for i in 0..=buf.len() {
            if i == buf.len() || buf[i] == b'\n' {
                let mut end = i;
                if end > start && buf[end - 1] == b'\r' {
                    end -= 1;
                }
                if buf[start..end].iter().any(|b| !b.is_ascii_whitespace()) {
                    spans.push((start as u32, (end - start) as u32));
                }
                start = i + 1;
            }
        }
        let word = |&(off, len): &(u32, u32)| &buf[off as usize..(off as usize + len as usize)];
        spans.sort_unstable_by(|a, b| word(a).cmp(word(b)));
        spans.dedup_by(|a, b| word(a) == word(b));
        spans.shrink_to_fit();
        Ok(MappedVocab {
            map: Arc::new(map),
            spans,
        })
    }

    #[inline(always)]
    pub(super) fn word(&self, i: usize) -> &[u8] {
        let (o, l) = self.spans[i];
        &self.map[o as usize..o as usize + l as usize]
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zip_crc_vectors() {
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xcbf43926);
    }

    #[test]
    fn checked_range_never_wraps() {
        let b = &[0, 1, 2];
        assert!(checked(b, 0, 3).is_ok());
        assert!(checked(b, 3, 0).is_ok());
        assert!(checked(b, 3, 1).is_err());
        assert!(checked(b, 1, usize::MAX).is_err());
        assert!(checked(b, usize::MAX, 1).is_err());
    }
}
