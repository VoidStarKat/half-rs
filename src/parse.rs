use core::cmp::Ordering;
use core::num::ParseFloatError;
use core::str::FromStr;

/// Parses a decimal floating-point string directly to IEEE 754 `binary16` (`f16`) bits
/// with exact round-to-nearest-even semantics (no intermediate `f32` double-rounding).
pub(crate) fn parse_f16_bits(src: &str) -> Result<u16, ParseFloatError> {
    parse_half_bits::<10, 15, 31>(src)
}

/// Parses a decimal floating-point string directly to `bfloat16` (`bf16`) bits
/// with exact round-to-nearest-even semantics (no intermediate `f32` double-rounding).
pub(crate) fn parse_bf16_bits(src: &str) -> Result<u16, ParseFloatError> {
    parse_half_bits::<7, 127, 255>(src)
}

/// Exact decimal-to-16-bit-float parser parameterized by `(MANT_BITS, EXP_BIAS, MAX_BIASED_EXP)`.
///
/// Every rounding midpoint between adjacent `f16` or `bf16` values is an exact normal `f64`
/// (smallest midpoint is `2^-25` for `f16` and `2^-134` for `bf16`, both well above `2^-1022`;
/// largest overflow midpoint is `4095 * 2^4` for `f16` and `511 * 2^119` for `bf16`).
///
/// Therefore, after parsing `val = f64::from_str(src)?`, double-rounding can only occur when
/// `|val|` equals an exact 16-bit midpoint `k * 2^e`. In that rare case we compare the exact
/// decimal string `src` directly against the finite decimal expansion of `k * 2^e`.
fn parse_half_bits<const MANT_BITS: u32, const EXP_BIAS: i32, const MAX_BIASED_EXP: u16>(
    src: &str,
) -> Result<u16, ParseFloatError> {
    let val = f64::from_str(src)?;
    let bits = val.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let abs_bits = bits & 0x7FFF_FFFF_FFFF_FFFF;

    let inf_bits = MAX_BIASED_EXP << MANT_BITS;
    let qnan_bits = inf_bits | (1u16 << (MANT_BITS - 1));

    if val.is_nan() {
        return Ok(sign | qnan_bits);
    }
    if val.is_infinite() {
        return Ok(sign | inf_bits);
    }
    if abs_bits == 0 {
        return Ok(sign);
    }

    let raw_exp = (abs_bits >> 52) as i32;
    if raw_exp == 0 {
        // f64 subnormal (< 2^-1022), strictly below half the smallest f16/bf16 subnormal.
        return Ok(sign);
    }

    let f64_exp = raw_exp - 1023;
    let f64_frac = abs_bits & ((1u64 << 52) - 1);
    let sig53 = (1u64 << 52) | f64_frac;

    let min_normal_exp = 1 - EXP_BIAS;
    let max_normal_exp = (MAX_BIASED_EXP as i32) - 1 - EXP_BIAS;
    let subnormal_min_exp = min_normal_exp - (MANT_BITS as i32);
    let half_min_subnormal_exp = subnormal_min_exp - 1;

    if f64_exp < half_min_subnormal_exp {
        return Ok(sign);
    }
    if f64_exp > max_normal_exp {
        return Ok(sign | inf_bits);
    }

    if f64_exp >= min_normal_exp {
        let shift = 52 - MANT_BITS;
        let lower = (sig53 >> shift) as u16;
        let rem = sig53 & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);

        let biased_exp = (f64_exp + EXP_BIAS) as u16;
        let base_bits = (biased_exp << MANT_BITS) | (lower & ((1u16 << MANT_BITS) - 1));

        let mag_bits = match rem.cmp(&half) {
            Ordering::Less => base_bits,
            Ordering::Greater => base_bits + 1,
            Ordering::Equal => {
                let k = (lower << 1) | 1;
                let e = f64_exp - (MANT_BITS as i32) - 1;
                match compare_abs_decimal_to_dyadic(src, k, e) {
                    Ordering::Less => base_bits,
                    Ordering::Greater => base_bits + 1,
                    Ordering::Equal => base_bits + (base_bits & 1),
                }
            }
        };
        Ok(sign | mag_bits)
    } else {
        // Subnormal range (including 0 <-> min_subnormal and max_subnormal <-> min_normal).
        let shift = (52 + subnormal_min_exp - f64_exp) as u32;
        let lower = (sig53 >> shift) as u16;
        let rem = sig53 & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);

        let mag_bits = match rem.cmp(&half) {
            Ordering::Less => lower,
            Ordering::Greater => lower + 1,
            Ordering::Equal => {
                let k = (lower << 1) | 1;
                let e = half_min_subnormal_exp;
                match compare_abs_decimal_to_dyadic(src, k, e) {
                    Ordering::Less => lower,
                    Ordering::Greater => lower + 1,
                    Ordering::Equal => lower + (lower & 1),
                }
            }
        };
        Ok(sign | mag_bits)
    }
}

/// Compares the exact magnitude of a valid finite nonzero decimal string `src` against
/// the dyadic rational `k * 2^e` (`k` odd, `k < 4096`, `-134 <= e <= 119`).
fn compare_abs_decimal_to_dyadic(src: &str, k: u16, e: i32) -> Ordering {
    let mut mid_digits = [0u8; 144];
    let (mid_len, mid_exp10) = dyadic_to_decimal_digits(k, e, &mut mid_digits);

    let bytes = src.as_bytes();
    let mut i = 0;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }

    // Locate mantissa bounds (before optional 'e'/'E'), decimal point, and first nonzero digit.
    let mut first_nz: Option<usize> = None;
    let mut first_nz_in_frac = false;
    let mut first_nz_pos: i64 = 0;
    let mut seen_dot = false;
    let mut int_digits_before_dot: i64 = 0;
    let mut frac_pos: i64 = 0;

    while i < bytes.len() && bytes[i] != b'e' && bytes[i] != b'E' {
        let b = bytes[i];
        if b == b'.' {
            seen_dot = true;
        } else if !seen_dot {
            if first_nz.is_none() && b != b'0' {
                first_nz = Some(i);
                first_nz_pos = int_digits_before_dot;
            }
            int_digits_before_dot += 1;
        } else {
            if first_nz.is_none() && b != b'0' {
                first_nz = Some(i);
                first_nz_in_frac = true;
                first_nz_pos = -frac_pos;
            }
            frac_pos += 1;
        }
        i += 1;
    }
    let mant_end = i;

    let Some(start_idx) = first_nz else {
        // Zero is strictly less than any positive dyadic midpoint.
        return Ordering::Less;
    };

    // Normalized decimal exponent of `src` before applying the explicit `e`/`E` exponent:
    // if `src` is `0.d0 d1 ... * 10^exp10`, then `1.5` has `exp10 = 1`, `0.05` has `exp10 = -1`.
    let base_exp10 = if first_nz_in_frac {
        first_nz_pos
    } else {
        int_digits_before_dot - first_nz_pos
    };

    // Parse optional explicit decimal exponent with saturation in i64.
    let mut explicit_exp: i64 = 0;
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        let mut neg_exp = false;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            neg_exp = bytes[i] == b'-';
            i += 1;
        }
        while i < bytes.len() {
            let d = (bytes[i] - b'0') as i64;
            explicit_exp = explicit_exp.saturating_mul(10).saturating_add(d);
            i += 1;
        }
        if neg_exp {
            explicit_exp = explicit_exp.saturating_neg();
        }
    }

    let src_exp10 = base_exp10.saturating_add(explicit_exp);
    match src_exp10.cmp(&(mid_exp10 as i64)) {
        Ordering::Less => return Ordering::Less,
        Ordering::Greater => return Ordering::Greater,
        Ordering::Equal => {}
    }

    // Same order of magnitude: compare significant digits left to right.
    let mut m_idx = 0usize;
    let mut s_idx = start_idx;
    while s_idx < mant_end {
        let b = bytes[s_idx];
        s_idx += 1;
        if b == b'.' {
            continue;
        }
        let d = b - b'0';
        if m_idx < mid_len {
            match d.cmp(&mid_digits[m_idx]) {
                Ordering::Less => return Ordering::Less,
                Ordering::Greater => return Ordering::Greater,
                Ordering::Equal => m_idx += 1,
            }
        } else if d != 0 {
            return Ordering::Greater;
        }
    }

    if m_idx < mid_len {
        Ordering::Less
    } else {
        Ordering::Equal
    }
}

/// Computes the normalized decimal digits of `k * 2^e` (`k < 4096`, `-134 <= e <= 119`)
/// as `0.digits[0..len] * 10^exp10` with `digits[0] != 0` and `digits[len - 1] != 0`.
fn dyadic_to_decimal_digits(k: u16, e: i32, out: &mut [u8; 144]) -> (usize, i32) {
    // 6 x u64 = 384 bits easily holds max(4095 * 2^119, 511 * 5^134 < 2^321).
    let mut limbs = [0u64; 6];
    limbs[0] = k as u64;
    let mut active = 1usize;

    let dec_shift = if e >= 0 {
        let shift = e as u32;
        let word_shift = (shift / 64) as usize;
        let bit_shift = shift % 64;
        limbs[0] = 0;
        let val = k as u64;
        limbs[word_shift] = val << bit_shift;
        if bit_shift > 0 && (val >> (64 - bit_shift)) != 0 {
            limbs[word_shift + 1] = val >> (64 - bit_shift);
            active = word_shift + 2;
        } else {
            active = word_shift + 1;
        }
        0i32
    } else {
        let mut pow5 = (-e) as u32;
        // Multiply in chunks of 5^13 = 1_220_703_125 (< 2^31) to keep loop tiny.
        const FIVE_13: u64 = 1_220_703_125;
        while pow5 > 0 {
            let mult = if pow5 >= 13 {
                pow5 -= 13;
                FIVE_13
            } else {
                let mut m = 1u64;
                for _ in 0..pow5 {
                    m *= 5;
                }
                pow5 = 0;
                m
            };
            let mut carry = 0u128;
            for limb in &mut limbs[..active] {
                let prod = (*limb as u128) * (mult as u128) + carry;
                *limb = prod as u64;
                carry = prod >> 64;
            }
            if carry != 0 {
                limbs[active] = carry as u64;
                active += 1;
            }
        }
        e
    };

    // Extract decimal digits in reverse via division by 10^9.
    let mut rev = [0u8; 144];
    let mut rev_len = 0usize;
    while active > 0 {
        let mut rem = 0u128;
        for idx in (0..active).rev() {
            let cur = (rem << 64) | (limbs[idx] as u128);
            limbs[idx] = (cur / 1_000_000_000) as u64;
            rem = cur % 1_000_000_000;
        }
        while active > 0 && limbs[active - 1] == 0 {
            active -= 1;
        }
        let mut chunk = rem as u32;
        if active > 0 {
            for _ in 0..9 {
                rev[rev_len] = (chunk % 10) as u8;
                rev_len += 1;
                chunk /= 10;
            }
        } else {
            while chunk > 0 {
                rev[rev_len] = (chunk % 10) as u8;
                rev_len += 1;
                chunk /= 10;
            }
        }
    }

    let total_digits = rev_len;
    let exp10 = (total_digits as i32) + dec_shift;

    // Reverse into `out` and strip trailing zeros.
    for i in 0..total_digits {
        out[i] = rev[total_digits - 1 - i];
    }
    let mut len = total_digits;
    while len > 0 && out[len - 1] == 0 {
        len -= 1;
    }
    (len, exp10)
}

#[cfg(all(test, feature = "alloc"))]
mod test {
    use super::*;
    use alloc::format;
    use alloc::string::String;

    fn format_dyadic(k: u16, e: i32) -> (String, String, String) {
        let mut digits = [0u8; 144];
        let (len, exp10) = dyadic_to_decimal_digits(k, e, &mut digits);
        let mut exact = String::with_capacity(len + 16);
        exact.push((b'0' + digits[0]) as char);
        exact.push('.');
        for &d in &digits[1..len] {
            exact.push((b'0' + d) as char);
        }
        let sci_exp = exp10 - 1;
        let exact_str = format!("{exact}e{sci_exp}");
        // Strictly above midpoint (10^-30 relative below last digit, well inside half an f64 ULP).
        let above_str = format!("{exact}0000000000000000000000001e{sci_exp}");
        // Strictly below midpoint: decrement last digit by 1 and append 9s.
        let mut below_digits = [0u8; 144];
        below_digits[..len].copy_from_slice(&digits[..len]);
        below_digits[len - 1] -= 1;
        let mut below = String::with_capacity(len + 40);
        below.push((b'0' + below_digits[0]) as char);
        below.push('.');
        for &d in &below_digits[1..len] {
            below.push((b'0' + d) as char);
        }
        below.push_str("9999999999999999999999999");
        let below_str = format!("{below}e{sci_exp}");
        (below_str, exact_str, above_str)
    }

    #[test]
    fn test_exhaustive_f16_midpoints() {
        for lower in 0u16..=0x7bff {
            let exp_bits = (lower >> 10) & 0x1f;
            let mant = lower & 0x3ff;
            let (k, e) = if exp_bits == 0 {
                ((mant << 1) | 1, -25)
            } else {
                (
                    (((1u16 << 10) | mant) << 1) | 1,
                    (exp_bits as i32) - 15 - 11,
                )
            };
            let (below, exact, above) = format_dyadic(k, e);
            let want_even = lower + (lower & 1);
            assert_eq!(parse_f16_bits(&below).unwrap(), lower, "below {lower:#06x}");
            assert_eq!(
                parse_f16_bits(&exact).unwrap(),
                want_even,
                "exact {lower:#06x}"
            );
            assert_eq!(
                parse_f16_bits(&above).unwrap(),
                lower + 1,
                "above {lower:#06x}"
            );
        }
    }

    #[test]
    fn test_exhaustive_bf16_midpoints() {
        for lower in 0u16..=0x7f7f {
            let exp_bits = (lower >> 7) & 0xff;
            let mant = lower & 0x7f;
            let (k, e) = if exp_bits == 0 {
                ((mant << 1) | 1, -134)
            } else {
                ((((1u16 << 7) | mant) << 1) | 1, (exp_bits as i32) - 127 - 8)
            };
            let (below, exact, above) = format_dyadic(k, e);
            let want_even = lower + (lower & 1);
            assert_eq!(
                parse_bf16_bits(&below).unwrap(),
                lower,
                "below {lower:#06x}"
            );
            assert_eq!(
                parse_bf16_bits(&exact).unwrap(),
                want_even,
                "exact {lower:#06x}"
            );
            assert_eq!(
                parse_bf16_bits(&above).unwrap(),
                lower + 1,
                "above {lower:#06x}"
            );
        }
    }
}
