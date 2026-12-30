#!/usr/bin/env python3
"""Build Project Biscuit's zero-RAM eMMC offline encyclopedia index (BFIX v1).

Packs:
  1. Structured Reference Pack (~400 high-precision entries): all 118 chemical
     elements, fundamental physics/math constants, solar system / continents /
     oceans, CS/HTTP/Linux/networking/crypto terms, and classic science/history/
     literature anchors.
  2. Simple English Wikipedia lead encyclopedia (wikimedia/wikipedia,
     20231101.simple), streamed via HuggingFace datasets.

Output format matches engine/src/flash_index.{h,c} byte-for-byte.
Uses lz4.block when available, with a pure-Python LZ4-block compressor fallback.

Usage:
  uv run --with datasets --with lz4 python3 engine/tools/build_flash_index.py \
      --out scratch/models/biscuit-facts.bfix --max-wiki 110000
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import sys
import time
import zlib
from typing import Dict, List, Optional, Tuple

try:
    import lz4.block as _lz4_block  # type: ignore
except ImportError:
    _lz4_block = None

BFIX_MAGIC = b"BFIX"
BFIX_VERSION = 1
BFIX_FLAGS = 0
BFIX_HEADER_SIZE = 64
BFIX_MAX_KEY_LEN = 200
BFIX_MAX_TITLE_LEN = 120
BFIX_MAX_SNIP_LEN = 300
DEFAULT_BLOCK_RAW = 16384


def fnv1a_64(data: bytes) -> int:
    h = 14695981039346656037
    prime = 1099511628211
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h ^= b
        h = (h * prime) & mask
    return h


def normalize_key(text: str) -> str:
    """Must match flash_index_normalize_key() in engine/src/flash_index.c byte-for-byte."""
    raw = text.encode("utf-8", errors="ignore")
    out = bytearray()
    prev_sp = True
    for c in raw:
        if c < 0x80:
            if 0x41 <= c <= 0x5A:
                c = c + 32
            if (0x61 <= c <= 0x7A) or (0x30 <= c <= 0x39):
                if len(out) >= BFIX_MAX_KEY_LEN:
                    break
                out.append(c)
                prev_sp = False
            else:
                if not prev_sp and len(out) < BFIX_MAX_KEY_LEN:
                    out.append(0x20)
                    prev_sp = True
        else:
            if len(out) >= BFIX_MAX_KEY_LEN:
                break
            out.append(c)
            prev_sp = False
    while out and out[-1] == 0x20:
        out.pop()
    s = bytes(out)
    for _ in range(2):
        if s.startswith(b"the ") and len(s) > 4:
            s = s[4:]
        elif s.startswith(b"an ") and len(s) > 3:
            s = s[3:]
        elif s.startswith(b"a ") and len(s) > 2:
            s = s[2:]
        else:
            break
    # Ensure valid UTF-8 if truncated on multi-byte boundary
    return s.decode("utf-8", errors="ignore")


def truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    b = text.encode("utf-8")
    if len(b) <= max_bytes:
        return text
    cut = b[:max_bytes]
    while cut and (cut[-1] & 0xC0) == 0x80:
        cut = cut[:-1]
    if cut and (cut[-1] & 0x80):
        # Avoid leaving an incomplete multi-byte lead byte
        try:
            return cut.decode("utf-8")
        except UnicodeDecodeError:
            cut = cut[:-1]
    return cut.decode("utf-8", errors="ignore")


def _encode_ext_len(out: bytearray, extra: int) -> None:
    while extra >= 255:
        out.append(255)
        extra -= 255
    out.append(extra)


def lz4_block_compress_python(src: bytes) -> bytes:
    """Pure-Python LZ4 raw block compressor (no size header)."""
    n = len(src)
    if n == 0:
        return b""
    out = bytearray()
    if n < 13:
        lit_len = n
        tok = (min(lit_len, 15) << 4)
        out.append(tok)
        if lit_len >= 15:
            _encode_ext_len(out, lit_len - 15)
        out.extend(src)
        return bytes(out)

    ht_bits = 14
    ht_size = 1 << ht_bits
    ht = [-1] * ht_size
    anchor = 0
    pos = 0
    limit = n - 12  # Last 5 bytes are always literals per LZ4 spec

    while pos < limit:
        seq = int.from_bytes(src[pos : pos + 4], "little")
        h = ((seq * 2654435761) & 0xFFFFFFFF) >> (32 - ht_bits)
        ref = ht[h]
        ht[h] = pos
        if ref < 0 or (pos - ref) > 65535 or src[ref : ref + 4] != src[pos : pos + 4]:
            pos += 1
            continue

        offset = pos - ref
        lit_len = pos - anchor
        # Extend match forward leaving at least 5 bytes at tail for literals
        max_match = (n - 5) - pos
        mlen = 4
        while mlen < max_match and src[ref + mlen] == src[pos + mlen]:
            mlen += 1

        lit_tok = min(lit_len, 15)
        match_tok = min(mlen - 4, 15)
        out.append((lit_tok << 4) | match_tok)
        if lit_len >= 15:
            _encode_ext_len(out, lit_len - 15)
        if lit_len:
            out.extend(src[anchor:pos])
        out.append(offset & 0xFF)
        out.append((offset >> 8) & 0xFF)
        if (mlen - 4) >= 15:
            _encode_ext_len(out, (mlen - 4) - 15)

        pos += mlen
        anchor = pos
        if pos < limit:
            seq2 = int.from_bytes(src[pos - 2 : pos + 2], "little")
            ht[((seq2 * 2654435761) & 0xFFFFFFFF) >> (32 - ht_bits)] = pos - 2

    # Final literal run
    lit_len = n - anchor
    out.append(min(lit_len, 15) << 4)
    if lit_len >= 15:
        _encode_ext_len(out, lit_len - 15)
    out.extend(src[anchor:])
    return bytes(out)


def compress_block(raw: bytes, use_python_lz4: bool = False) -> bytes:
    if not use_python_lz4 and _lz4_block is not None:
        comp = _lz4_block.compress(raw, store_size=False)
    else:
        comp = lz4_block_compress_python(raw)
    # Fall back to raw uncompressed if compression does not shrink the block.
    if len(comp) >= len(raw):
        return raw
    return comp


# ---------------------------------------------------------------------------
# Structured Reference Pack (~400 ultra-high-precision entries)
# ---------------------------------------------------------------------------

# (atomic_number, symbol, name, atomic_mass, category, short_note)
ELEMENTS: List[Tuple[int, str, str, str, str, str]] = [
    (1, "H", "Hydrogen", "1.008", "nonmetal", "Lightest element and most abundant chemical substance in the universe."),
    (2, "He", "Helium", "4.0026", "noble gas", "Colorless, odorless, inert gas; second lightest and second most abundant element."),
    (3, "Li", "Lithium", "6.94", "alkali metal", "Lightest metal and least dense solid element; widely used in rechargeable batteries."),
    (4, "Be", "Beryllium", "9.0122", "alkaline earth metal", "Lightweight, stiff gray metal used in aerospace alloys and X-ray windows."),
    (5, "B", "Boron", "10.81", "metalloid", "Used in borosilicate glass, semiconductors, and fiberglass."),
    (6, "C", "Carbon", "12.011", "nonmetal", "Forms the backbone of all known organic life; allotropes include diamond and graphite."),
    (7, "N", "Nitrogen", "14.007", "nonmetal", "Makes up about 78% of Earth's atmosphere by volume."),
    (8, "O", "Oxygen", "15.999", "nonmetal", "Makes up about 21% of Earth's atmosphere and is essential for aerobic respiration."),
    (9, "F", "Fluorine", "18.998", "halogen", "Most electronegative and reactive chemical element."),
    (10, "Ne", "Neon", "20.180", "noble gas", "Inert gas that emits a bright reddish-orange glow in high-voltage discharge tubes."),
    (11, "Na", "Sodium", "22.990", "alkali metal", "Soft, reactive metal that forms table salt (sodium chloride, NaCl) with chlorine."),
    (12, "Mg", "Magnesium", "24.305", "alkaline earth metal", "Lightweight silvery metal essential to chlorophyll and biological enzymes."),
    (13, "Al", "Aluminum", "26.982", "post-transition metal", "Most abundant metal in Earth's crust; lightweight and corrosion-resistant."),
    (14, "Si", "Silicon", "28.085", "metalloid", "Second most abundant element in Earth's crust; primary semiconductor for microchips."),
    (15, "P", "Phosphorus", "30.974", "nonmetal", "Essential component of DNA, RNA, and ATP energy molecules."),
    (16, "S", "Sulfur", "32.06", "nonmetal", "Yellow crystalline nonmetal used in sulfuric acid, vulcanized rubber, and proteins."),
    (17, "Cl", "Chlorine", "35.45", "halogen", "Reactive yellow-green gas used in water disinfection and table salt (NaCl)."),
    (18, "Ar", "Argon", "39.948", "noble gas", "Inert gas making up about 0.93% of Earth's atmosphere."),
    (19, "K", "Potassium", "39.098", "alkali metal", "Soft, reactive metal essential for nerve signaling and plant nutrition."),
    (20, "Ca", "Calcium", "40.078", "alkaline earth metal", "Essential for bones, teeth, muscle contraction, and limestone."),
    (21, "Sc", "Scandium", "44.956", "transition metal", "Lightweight silvery metal used in aerospace aluminum alloys."),
    (22, "Ti", "Titanium", "47.867", "transition metal", "Strong, low-density, corrosion-resistant metal used in aircraft and medical implants."),
    (23, "V", "Vanadium", "50.942", "transition metal", "Hard transition metal used to strengthen steel alloys."),
    (24, "Cr", "Chromium", "51.996", "transition metal", "Hard, lustrous metal essential to stainless steel for corrosion resistance."),
    (25, "Mn", "Manganese", "54.938", "transition metal", "Metal used in steelmaking and aluminum alloys."),
    (26, "Fe", "Iron", "55.845", "transition metal", "Most common element on Earth by mass; primary component of steel and hemoglobin."),
    (27, "Co", "Cobalt", "58.933", "transition metal", "Ferromagnetic metal used in lithium-ion batteries, superalloys, and vitamin B12."),
    (28, "Ni", "Nickel", "58.693", "transition metal", "Corrosion-resistant ferromagnetic metal used in stainless steel and coins."),
    (29, "Cu", "Copper", "63.546", "transition metal", "Highly conductive reddish metal widely used in electrical wiring and bronze."),
    (30, "Zn", "Zinc", "65.38", "transition metal", "Used to galvanize steel against rust and alloyed with copper to make brass."),
    (31, "Ga", "Gallium", "69.723", "post-transition metal", "Soft metal melting at 29.76 °C; used in LEDs and GaN semiconductors."),
    (32, "Ge", "Germanium", "72.630", "metalloid", "Semiconductor used in early transistors, fiber optics, and infrared lenses."),
    (33, "As", "Arsenic", "74.922", "metalloid", "Toxic metalloid used in some semiconductors and wood preservatives."),
    (34, "Se", "Selenium", "78.971", "nonmetal", "Trace essential nutrient used in glassmaking and solar cells."),
    (35, "Br", "Bromine", "79.904", "halogen", "One of only two elements (with mercury) liquid at standard room temperature."),
    (36, "Kr", "Krypton", "83.798", "noble gas", "Colorless inert gas used in specialty lighting and photography flashes."),
    (37, "Rb", "Rubidium", "85.468", "alkali metal", "Soft, reactive metal used in precision atomic clocks."),
    (38, "Sr", "Strontium", "87.62", "alkaline earth metal", "Produces bright crimson flames in fireworks."),
    (39, "Y", "Yttrium", "88.906", "transition metal", "Rare-earth-like metal used in LED phosphors, lasers, and superconductors."),
    (40, "Zr", "Zirconium", "91.224", "transition metal", "Corrosion-resistant metal used in nuclear fuel cladding and ceramics."),
    (41, "Nb", "Niobium", "92.906", "transition metal", "Used in superconducting magnets and high-strength steel."),
    (42, "Mo", "Molybdenum", "95.95", "transition metal", "High-melting transition metal used to harden steel alloys."),
    (43, "Tc", "Technetium", "98", "transition metal", "Lightest element with no stable isotopes; used in nuclear medicine imaging."),
    (44, "Ru", "Ruthenium", "101.07", "transition metal", "Hard platinum-group metal used in electronics and catalysts."),
    (45, "Rh", "Rhodium", "102.91", "transition metal", "Rare, reflective platinum-group metal used in catalytic converters."),
    (46, "Pd", "Palladium", "106.42", "transition metal", "Platinum-group metal used in catalytic converters, electronics, and dentistry."),
    (47, "Ag", "Silver", "107.87", "transition metal", "Highest electrical and thermal conductivity of any metal."),
    (48, "Cd", "Cadmium", "112.41", "transition metal", "Soft toxic metal historically used in NiCd batteries and pigments."),
    (49, "In", "Indium", "114.82", "post-transition metal", "Soft silvery metal used in transparent touchscreen coatings (ITO)."),
    (50, "Sn", "Tin", "118.71", "post-transition metal", "Corrosion-resistant metal used in solder and bronze alloys."),
    (51, "Sb", "Antimony", "121.76", "metalloid", "Used in flame retardants and lead alloys."),
    (52, "Te", "Tellurium", "127.60", "metalloid", "Brittle metalloid used in thermoelectric devices and thin-film solar panels."),
    (53, "I", "Iodine", "126.90", "halogen", "Dark crystalline halogen essential for human thyroid hormones."),
    (54, "Xe", "Xenon", "131.29", "noble gas", "Heavy inert gas used in ion thrusters, flash lamps, and anesthesia."),
    (55, "Cs", "Cesium", "132.91", "alkali metal", "Basis for the SI second via the cesium-133 atomic clock transition."),
    (56, "Ba", "Barium", "137.33", "alkaline earth metal", "Soft silvery metal used in medical X-ray contrast and green fireworks."),
    (57, "La", "Lanthanum", "138.91", "lanthanide", "First lanthanide element; used in camera lenses and hybrid battery anodes."),
    (58, "Ce", "Cerium", "140.12", "lanthanide", "Most abundant rare-earth element; used in catalytic converters and glass polishing."),
    (59, "Pr", "Praseodymium", "140.91", "lanthanide", "Rare-earth metal used in strong magnets and aircraft engines."),
    (60, "Nd", "Neodymium", "144.24", "lanthanide", "Key element in powerful neodymium-iron-boron permanent magnets."),
    (61, "Pm", "Promethium", "145", "lanthanide", "Radioactive lanthanide with no stable isotopes."),
    (62, "Sm", "Samarium", "150.36", "lanthanide", "Rare-earth metal used in high-temperature permanent magnets."),
    (63, "Eu", "Europium", "151.96", "lanthanide", "Rare-earth element used in red and blue phosphors and euro banknote anti-counterfeiting."),
    (64, "Gd", "Gadolinium", "157.25", "lanthanide", "Paramagnetic rare-earth element used in MRI contrast agents."),
    (65, "Tb", "Terbium", "158.93", "lanthanide", "Rare-earth metal used in green phosphors and solid-state devices."),
    (66, "Dy", "Dysprosium", "162.50", "lanthanide", "Rare-earth metal added to neodymium magnets for high-heat stability."),
    (67, "Ho", "Holmium", "164.93", "lanthanide", "Has the highest magnetic moment of any naturally occurring element."),
    (68, "Er", "Erbium", "167.26", "lanthanide", "Rare-earth metal used in fiber-optic signal amplifiers."),
    (69, "Tm", "Thulium", "168.93", "lanthanide", "Least abundant stable rare-earth element; used in portable X-ray sources."),
    (70, "Yb", "Ytterbium", "173.05", "lanthanide", "Rare-earth metal used in optical lattice atomic clocks and fiber lasers."),
    (71, "Lu", "Lutetium", "174.97", "lanthanide", "Densest and hardest lanthanide; used in PET scan detectors."),
    (72, "Hf", "Hafnium", "178.49", "transition metal", "Used in nuclear reactor control rods and modern microchip gate dielectrics."),
    (73, "Ta", "Tantalum", "180.95", "transition metal", "Highly corrosion-resistant metal used in electronic capacitors and implants."),
    (74, "W", "Tungsten", "183.84", "transition metal", "Has the highest melting point of all pure metals (3,422 °C)."),
    (75, "Re", "Rhenium", "186.21", "transition metal", "Dense, rare metal used in jet-engine superalloys and catalysts."),
    (76, "Os", "Osmium", "190.23", "transition metal", "Densest naturally occurring element (22.59 g/cm³)."),
    (77, "Ir", "Iridium", "192.22", "transition metal", "Most corrosion-resistant metal; marks the K-Pg asteroid impact layer."),
    (78, "Pt", "Platinum", "195.08", "transition metal", "Dense, malleable precious metal used in catalytic converters and jewelry."),
    (79, "Au", "Gold", "196.97", "transition metal", "Dense, unreactive precious metal prized for electronics, jewelry, and currency reserves."),
    (80, "Hg", "Mercury", "200.59", "transition metal", "Only metal that is liquid at standard room temperature; historically called quicksilver."),
    (81, "Tl", "Thallium", "204.38", "post-transition metal", "Soft, highly toxic metal used in specialty infrared optics."),
    (82, "Pb", "Lead", "207.2", "post-transition metal", "Dense, soft, toxic metal used in lead-acid batteries and radiation shielding."),
    (83, "Bi", "Bismuth", "208.98", "post-transition metal", "Brittle, low-toxicity metal known for iridescent hopper crystals and Pepto-Bismol."),
    (84, "Po", "Polonium", "209", "post-transition metal", "Rare, highly radioactive element discovered by Marie and Pierre Curie in 1898."),
    (85, "At", "Astatine", "210", "halogen", "Rarest naturally occurring element in Earth's crust; strongly radioactive."),
    (86, "Rn", "Radon", "222", "noble gas", "Colorless, odorless, radioactive noble gas produced by decay of uranium and radium."),
    (87, "Fr", "Francium", "223", "alkali metal", "Extremely unstable, radioactive alkali metal."),
    (88, "Ra", "Radium", "226", "alkaline earth metal", "Radioactive luminescent element discovered by Marie and Pierre Curie in 1898."),
    (89, "Ac", "Actinium", "227", "actinide", "Radioactive metal that gives its name to the actinide series."),
    (90, "Th", "Thorium", "232.04", "actinide", "Weakly radioactive metal investigated for nuclear breeder reactors."),
    (91, "Pa", "Protactinium", "231.04", "actinide", "Dense, silvery radioactive actinide metal."),
    (92, "U", "Uranium", "238.03", "actinide", "Heavy radioactive metal; isotope U-235 fuels most nuclear power reactors."),
    (93, "Np", "Neptunium", "237", "actinide", "First synthetic transuranium element, produced in 1940."),
    (94, "Pu", "Plutonium", "244", "actinide", "Heavy radioactive actinide used in nuclear weapons and spacecraft RTGs."),
    (95, "Am", "Americium", "243", "actinide", "Synthetic radioactive element commonly used in ionization smoke detectors."),
    (96, "Cm", "Curium", "247", "actinide", "Synthetic radioactive element named after Marie and Pierre Curie."),
    (97, "Bk", "Berkelium", "247", "actinide", "Synthetic radioactive element named after Berkeley, California."),
    (98, "Cf", "Californium", "251", "actinide", "Synthetic radioactive element; Cf-252 is a strong neutron source."),
    (99, "Es", "Einsteinium", "252", "actinide", "Synthetic radioactive element named after Albert Einstein."),
    (100, "Fm", "Fermium", "257", "actinide", "Synthetic radioactive element named after Enrico Fermi."),
    (101, "Md", "Mendelevium", "258", "actinide", "Synthetic radioactive element named after Dmitri Mendeleev."),
    (102, "No", "Nobelium", "259", "actinide", "Synthetic radioactive element named after Alfred Nobel."),
    (103, "Lr", "Lawrencium", "266", "actinide", "Final actinide element, named after Ernest Lawrence."),
    (104, "Rf", "Rutherfordium", "267", "transition metal", "Synthetic superheavy element named after Ernest Rutherford."),
    (105, "Db", "Dubnium", "268", "transition metal", "Synthetic superheavy element named after Dubna, Russia."),
    (106, "Sg", "Seaborgium", "269", "transition metal", "Synthetic superheavy element named after Glenn T. Seaborg."),
    (107, "Bh", "Bohrium", "270", "transition metal", "Synthetic superheavy element named after Niels Bohr."),
    (108, "Hs", "Hassium", "277", "transition metal", "Synthetic superheavy element named after Hesse, Germany."),
    (109, "Mt", "Meitnerium", "278", "transition metal", "Synthetic superheavy element named after Lise Meitner."),
    (110, "Ds", "Darmstadtium", "281", "transition metal", "Synthetic superheavy element named after Darmstadt, Germany."),
    (111, "Rg", "Roentgenium", "282", "transition metal", "Synthetic superheavy element named after Wilhelm Röntgen."),
    (112, "Cn", "Copernicium", "285", "transition metal", "Synthetic superheavy element named after Nicolaus Copernicus."),
    (113, "Nh", "Nihonium", "286", "post-transition metal", "Synthetic superheavy element discovered in Japan (Nihon)."),
    (114, "Fl", "Flerovium", "289", "post-transition metal", "Synthetic superheavy element named after the Flerov Laboratory."),
    (115, "Mc", "Moscovium", "290", "post-transition metal", "Synthetic superheavy element named after the Moscow region."),
    (116, "Lv", "Livermorium", "293", "post-transition metal", "Synthetic superheavy element named after Lawrence Livermore National Laboratory."),
    (117, "Ts", "Tennessine", "294", "halogen", "Synthetic superheavy element named after Tennessee."),
    (118, "Og", "Oganesson", "294", "noble gas", "Heaviest known chemical element, named after Yuri Oganessian."),
]

STRUCTURED_FACTS: List[Tuple[str, str, str]] = [
    # Fundamental physics & math constants (key, title, snippet)
    ("speed of light", "Speed of light", "The exact speed of light in a vacuum (c) is 299,792,458 meters per second (about 186,282 miles per second or 300,000 km/s)."),
    ("speed of sound", "Speed of sound", "In dry air at 20 °C (68 °F), the speed of sound is about 343 meters per second (1,235 km/h or 767 mph)."),
    ("gravitational constant", "Gravitational constant", "The Newtonian gravitational constant G is approximately 6.67430 × 10⁻¹¹ m³·kg⁻¹·s⁻²."),
    ("standard gravity", "Standard gravity", "Standard acceleration due to gravity on Earth (g) is 9.80665 m/s² (about 32.174 ft/s²)."),
    ("planck constant", "Planck constant", "The exact Planck constant (h) is 6.62607015 × 10⁻³⁴ J·s; the reduced constant ħ = h/(2π) is 1.054571817 × 10⁻³⁴ J·s."),
    ("boltzmann constant", "Boltzmann constant", "The exact Boltzmann constant (kB) is 1.380649 × 10⁻²³ J/K, linking temperature to thermal energy."),
    ("avogadro constant", "Avogadro constant", "The exact Avogadro constant (NA) is 6.02214076 × 10²³ entities per mole."),
    ("avogadro's number", "Avogadro constant", "Avogadro's number is exactly 6.02214076 × 10²³ particles per mole."),
    ("elementary charge", "Elementary charge", "The exact elementary electric charge (e) of a proton or electron magnitude is 1.602176634 × 10⁻¹⁹ coulombs."),
    ("gas constant", "Molar gas constant", "The ideal molar gas constant R = NA·kB is 8.314462618 J/(mol·K)."),
    ("stefan boltzmann constant", "Stefan-Boltzmann constant", "The Stefan-Boltzmann constant σ is 5.670374419 × 10⁻⁸ W·m⁻²·K⁻⁴."),
    ("electron mass", "Electron mass", "The rest mass of an electron is approximately 9.1093837 × 10⁻³¹ kg (0.511 MeV/c²)."),
    ("proton mass", "Proton mass", "The rest mass of a proton is approximately 1.67262192 × 10⁻²⁷ kg (938.27 MeV/c²)."),
    ("neutron mass", "Neutron mass", "The rest mass of a neutron is approximately 1.67492750 × 10⁻²⁷ kg (939.57 MeV/c²)."),
    ("fine structure constant", "Fine-structure constant", "The dimensionless fine-structure constant α is approximately 1/137.035999 (0.00729735)."),
    ("vacuum permittivity", "Vacuum permittivity", "Electric constant ε₀ is approximately 8.8541878128 × 10⁻¹² F/m."),
    ("vacuum permeability", "Vacuum permeability", "Magnetic constant μ₀ is approximately 1.25663706212 × 10⁻⁶ N/A²."),
    ("coulomb constant", "Coulomb constant", "Coulomb's constant ke = 1/(4πε₀) is approximately 8.98755179 × 10⁹ N·m²/C²."),
    ("faraday constant", "Faraday constant", "The Faraday constant F = NA·e is approximately 96,485.33212 C/mol."),
    ("rydberg constant", "Rydberg constant", "The Rydberg constant R∞ is approximately 1.0973731568 × 10⁷ m⁻¹."),
    ("pi", "Pi (π)", "Pi (π) is the irrational ratio of a circle's circumference to its diameter, approximately 3.141592653589793."),
    ("euler's number", "Euler's number (e)", "Euler's number (e) is the base of natural logarithms, approximately 2.718281828459045."),
    ("golden ratio", "Golden ratio (φ)", "The golden ratio φ = (1 + √5)/2 is approximately 1.618033988749895."),
    ("euler mascheroni constant", "Euler-Mascheroni constant", "The Euler-Mascheroni constant (γ) is approximately 0.5772156649."),
    ("tau", "Tau (τ)", "Tau (τ = 2π) is the ratio of a circle's circumference to its radius, approximately 6.283185307179586."),
    ("absolute zero", "Absolute zero", "Absolute zero is the lowest possible temperature: 0 K, −273.15 °C, or −459.67 °F."),
    ("boiling point of water", "Boiling point of water", "At standard atmospheric pressure (1 atm / 101.325 kPa), pure water boils at 100 °C (212 °F, 373.15 K)."),
    ("freezing point of water", "Freezing point of water", "At standard atmospheric pressure (1 atm), pure water freezes at 0 °C (32 °F, 273.15 K)."),
    ("standard atmosphere", "Standard atmosphere", "One standard atmosphere (1 atm) equals exactly 101,325 pascals (1,013.25 hPa / 760 mmHg / 14.696 psi)."),
    ("astronomical unit", "Astronomical unit (AU)", "One astronomical unit is exactly 149,597,870,700 meters (about 92.96 million miles), the average Earth-Sun distance."),
    ("light year", "Light-year", "One light-year is the distance light travels in a vacuum in one Julian year: 9.4607 × 10¹⁵ meters (about 5.879 trillion miles)."),
    ("parsec", "Parsec", "One parsec equals about 3.26156 light-years (3.0857 × 10¹⁶ meters or 206,265 AU)."),
    ("room temperature", "Room temperature", "Standard scientific room temperature is typically 20–25 °C (68–77 °F, 293–298 K)."),
    ("water", "Water", "Water (H₂O) covers about 71% of Earth's surface. At 1 atm, pure water freezes at 0 °C (32 °F) and boils at 100 °C (212 °F)."),

    # Solar system, continents, oceans, landmarks
    ("sun", "Sun", "The Sun is a G-type main-sequence star containing 99.86% of the Solar System's mass, about 1.39 million km wide and 1 AU from Earth."),
    ("mercury (planet)", "Mercury (planet)", "Mercury is the smallest and innermost planet of the Solar System, completing an orbit around the Sun in 88 Earth days."),
    ("venus", "Venus", "Venus is the second planet from the Sun and the hottest planet (about 465 °C surface temperature) due to a dense CO₂ greenhouse effect."),
    ("earth", "Earth", "Earth is the third planet from the Sun, about 12,742 km in diameter, with an orbital period of 365.25 days and one natural satellite (the Moon)."),
    ("mars", "Mars", "Mars is the fourth planet from the Sun, known as the Red Planet for iron oxide dust, with a 687-day year and two moons (Phobos and Deimos)."),
    ("jupiter", "Jupiter", "Jupiter is the largest planet in the Solar System, a gas giant about 139,820 km wide with 11 times Earth's diameter and the Great Red Spot."),
    ("saturn", "Saturn", "Saturn is the sixth planet from the Sun, a gas giant famous for its extensive icy ring system and largest moon, Titan."),
    ("uranus", "Uranus", "Uranus is the seventh planet from the Sun, an ice giant that rotates on its side with an axial tilt of about 97.8 degrees."),
    ("neptune", "Neptune", "Neptune is the eighth and farthest known major planet from the Sun, an ice giant with supersonic winds over 2,000 km/h."),
    ("pluto", "Pluto", "Pluto is a dwarf planet in the Kuiper belt, discovered by Clyde Tombaugh in 1930, with a diameter of about 2,377 km."),
    ("moon", "Moon", "Earth's only natural satellite, about 3,474 km wide and averaging 384,400 km from Earth, orbiting every 27.3 days."),
    ("solar system", "Solar System", "The Solar System consists of the Sun and eight planets orbiting it: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune."),
    ("milky way", "Milky Way", "The Milky Way is our barred spiral galaxy, roughly 100,000 light-years across and containing an estimated 100–400 billion stars."),
    ("africa", "Africa", "Africa is the world's second-largest and second-most-populous continent, covering about 30.3 million km² across 54 countries."),
    ("antarctica", "Antarctica", "Antarctica is Earth's southernmost and fifth-largest continent, covered by ice up to 4.8 km thick and governed by the Antarctic Treaty."),
    ("asia", "Asia", "Asia is Earth's largest and most populous continent, covering about 44.6 million km² (roughly 30% of Earth's land area)."),
    ("europe", "Europe", "Europe is the second-smallest continent by area (about 10.2 million km²), located entirely in the Northern Hemisphere."),
    ("north america", "North America", "North America is the third-largest continent by area (about 24.7 million km²), bordered by the Arctic, Atlantic, and Pacific oceans."),
    ("south america", "South America", "South America is the fourth-largest continent (about 17.8 million km²), home to the Andes mountains and Amazon Rainforest."),
    ("oceania", "Oceania", "Oceania is a geographic region encompassing Australasia, Melanesia, Micronesia, and Polynesia, led in land area by Australia."),
    ("pacific ocean", "Pacific Ocean", "The Pacific Ocean is Earth's largest and deepest ocean, covering about 165.2 million km² and containing the Mariana Trench."),
    ("atlantic ocean", "Atlantic Ocean", "The Atlantic Ocean is the second-largest ocean, covering about 106.5 million km² between the Americas and Europe/Africa."),
    ("indian ocean", "Indian Ocean", "The Indian Ocean is the third-largest ocean, covering about 70.6 million km² bounded by Asia, Africa, and Australia."),
    ("southern ocean", "Southern Ocean", "The Southern (Antarctic) Ocean encircles Antarctica south of 60° S latitude and is Earth's fourth-largest ocean."),
    ("arctic ocean", "Arctic Ocean", "The Arctic Ocean is the smallest and shallowest of the world's five major oceans, located around the North Pole."),
    ("mount everest", "Mount Everest", "Mount Everest is Earth's highest mountain above sea level at 8,848.86 meters (29,031.7 ft), located in the Himalayas on the Nepal-Tibet border."),
    ("mariana trench", "Mariana Trench", "The Mariana Trench in the western Pacific Ocean is Earth's deepest oceanic trench; Challenger Deep reaches about 10,984 meters (36,037 ft)."),
    ("eiffel tower", "Eiffel Tower", "The Eiffel Tower is a wrought-iron lattice tower in Paris, France, designed by Gustave Eiffel's company and completed in 1889; it stands 330 meters tall."),
    ("statue of liberty", "Statue of Liberty", "The Statue of Liberty in New York Harbor was gifted by France to the United States in 1886, sculpted by Frédéric Auguste Bartholdi (93 m with pedestal)."),
    ("great wall of china", "Great Wall of China", "The Great Wall of China is a series of fortifications built across northern China from the 7th century BCE through the Ming dynasty, spanning over 21,000 km."),

    # Major CS / HTTP / Linux / networking / cryptography terms
    ("dns", "DNS (Domain Name System)", "DNS (Domain Name System) translates human-readable domain names like example.com into IP addresses for routing across the internet."),
    ("http", "HTTP", "HTTP (Hypertext Transfer Protocol) is the stateless application-layer protocol used to transfer web pages and APIs over TCP (port 80) or QUIC."),
    ("https", "HTTPS", "HTTPS is HTTP encrypted with TLS (usually port 443), providing confidentiality, integrity, and server authentication."),
    ("tcp", "TCP (Transmission Control Protocol)", "TCP is a connection-oriented transport protocol providing reliable, ordered, error-checked byte streams using a three-way handshake."),
    ("udp", "UDP (User Datagram Protocol)", "UDP is a lightweight, connectionless transport protocol offering low-latency datagrams without delivery guarantees or ordering."),
    ("ip", "IP (Internet Protocol)", "IP routes packets across networks using logical addresses (32-bit IPv4 or 128-bit IPv6)."),
    ("ipv4", "IPv4", "IPv4 uses 32-bit addresses (about 4.3 billion addresses), typically written as four dot-separated octets like 192.168.1.1."),
    ("ipv6", "IPv6", "IPv6 uses 128-bit addresses written in eight colon-separated hex groups, solving IPv4 address exhaustion."),
    ("tls", "TLS (Transport Layer Security)", "TLS is the cryptographic protocol that encrypts network connections such as HTTPS, succeeding deprecated SSL."),
    ("ssl", "SSL", "SSL (Secure Sockets Layer) was the precursor to TLS; all SSL versions are deprecated and replaced by TLS 1.2 and TLS 1.3."),
    ("ssh", "SSH (Secure Shell)", "SSH is an encrypted network protocol (default port 22) for secure remote command-line login, tunneling, and file transfer."),
    ("ftp", "FTP", "FTP (File Transfer Protocol) transfers files over ports 20/21 without encryption; modern deployments prefer SFTP or FTPS."),
    ("smtp", "SMTP", "SMTP (Simple Mail Transfer Protocol) is the standard protocol for sending and relaying email between mail servers."),
    ("imap", "IMAP", "IMAP synchronizes email folders and messages directly on a mail server across multiple devices."),
    ("pop3", "POP3", "POP3 retrieves email messages from a server for local storage, usually deleting them from the server afterward."),
    ("dhcp", "DHCP", "DHCP automatically assigns IP addresses, subnet masks, gateways, and DNS servers to devices joining a network."),
    ("arp", "ARP (Address Resolution Protocol)", "ARP maps IPv4 addresses to link-layer MAC addresses on a local Ethernet or Wi-Fi network."),
    ("icmp", "ICMP", "ICMP carries network diagnostics and error messages (such as ping echo requests and unreachable notices) over IP."),
    ("bgp", "BGP (Border Gateway Protocol)", "BGP exchanges routing reachability information between autonomous systems to form the global internet routing table."),
    ("nat", "NAT (Network Address Translation)", "NAT rewrites IP addresses in packet headers so many devices on a private LAN can share a public IPv4 address."),
    ("vpn", "VPN (Virtual Private Network)", "A VPN creates an encrypted tunnel over a public network to securely connect remote devices or sites."),
    ("lan", "LAN (Local Area Network)", "A LAN connects computers and devices within a limited area such as a home, office, or building."),
    ("wan", "WAN (Wide Area Network)", "A WAN spans large geographical areas, linking LANs via leased lines or the internet."),
    ("url", "URL (Uniform Resource Locator)", "A URL specifies the address and retrieval mechanism (scheme, host, port, path, query) of a web resource."),
    ("uri", "URI (Uniform Resource Identifier)", "A URI uniquely identifies a resource by location (URL), name (URN), or both."),
    ("html", "HTML", "HTML (HyperText Markup Language) is the standard markup language structuring web page content and semantics."),
    ("css", "CSS", "CSS (Cascading Style Sheets) controls the layout, typography, colors, and responsive styling of HTML documents."),
    ("javascript", "JavaScript", "JavaScript is the high-level, dynamically typed programming language powering interactive web browsers and Node.js servers."),
    ("json", "JSON", "JSON (JavaScript Object Notation) is a lightweight text format for structured data using objects, arrays, strings, numbers, booleans, and null."),
    ("xml", "XML", "XML (Extensible Markup Language) is a hierarchical tag-based markup format for encoding documents and structured data."),
    ("yaml", "YAML", "YAML is a human-readable, indentation-based data serialization format commonly used for configuration files."),
    ("sql", "SQL", "SQL (Structured Query Language) queries, updates, and defines schemas in relational databases."),
    ("rest", "REST", "REST (Representational State Transfer) is a stateless API architectural style mapping resources to URLs and HTTP methods (GET, POST, PUT, DELETE)."),
    ("graphql", "GraphQL", "GraphQL is a query language and runtime allowing API clients to request the exact fields they need in one round trip."),
    ("grpc", "gRPC", "gRPC is a high-performance RPC framework using HTTP/2 transport and compact Protocol Buffers serialization."),
    ("websocket", "WebSocket", "WebSocket provides a persistent, full-duplex TCP connection upgraded from HTTP for real-time bidirectional messaging."),
    ("cors", "CORS", "CORS (Cross-Origin Resource Sharing) uses HTTP headers to let servers declare which external origins browsers may read responses from."),
    ("oauth", "OAuth 2.0", "OAuth 2.0 is an authorization framework letting apps obtain scoped access tokens without handling user passwords."),
    ("jwt", "JWT (JSON Web Token)", "A JWT is a compact, URL-safe, signed (or encrypted) token encoding JSON claims for stateless authentication."),
    ("sha-256", "SHA-256", "SHA-256 is a cryptographic hash function in the SHA-2 family producing a fixed 256-bit (64 hex character) digest."),
    ("aes", "AES", "AES (Advanced Encryption Standard) is a symmetric block cipher using 128-bit blocks and 128-, 192-, or 256-bit keys."),
    ("rsa", "RSA", "RSA is an asymmetric public-key cryptosystem whose security relies on the hardness of factoring large semiprimes."),
    ("hmac", "HMAC", "HMAC (Hash-based Message Authentication Code) authenticates message integrity using a secret key and a cryptographic hash function."),
    ("linux", "Linux", "Linux is an open-source Unix-like operating system kernel first released by Linus Torvalds in 1991, powering servers, Android, and embedded devices."),
    ("unix", "Unix", "Unix is a multitasking, multiuser operating system family developed at Bell Labs starting in 1969 by Ken Thompson and Dennis Ritchie."),
    ("kernel", "Operating system kernel", "A kernel is the privileged core of an OS that manages CPU scheduling, memory, interrupts, filesystems, and hardware devices."),
    ("posix", "POSIX", "POSIX defines standard OS APIs, shell utilities, and threading interfaces for portability across Unix-like systems."),
    ("syscall", "System call", "A system call (syscall) is the controlled trap interface by which user-space programs request privileged services from the OS kernel."),
    ("mutex", "Mutex", "A mutex (mutual exclusion lock) guarantees that only one thread at a time can execute a protected critical section."),
    ("semaphore", "Semaphore", "A semaphore is a synchronization primitive holding a counter that controls concurrent access to a fixed pool of resources."),
    ("deadlock", "Deadlock", "Deadlock occurs when two or more threads wait indefinitely for locks held by each other, creating a cycle of blocked execution."),
    ("race condition", "Race condition", "A race condition is a bug where program behavior depends on unpredictable timing or interleaving of concurrent operations."),
    ("virtual memory", "Virtual memory", "Virtual memory maps process virtual addresses to physical RAM frames via page tables, providing isolation and larger address spaces."),
    ("page fault", "Page fault", "A page fault is a hardware trap raised when a program accesses a virtual memory page not currently mapped in physical RAM."),
    ("tlb", "TLB (Translation Lookaside Buffer)", "A TLB is a fast CPU cache storing recent virtual-to-physical memory page translations to avoid slow page-table walks."),
    ("simd", "SIMD", "SIMD (Single Instruction, Multiple Data) executes one CPU instruction across multiple packed data lanes simultaneously (e.g. ARM NEON, AVX)."),
    ("neon", "ARM NEON", "NEON is ARM's 128-bit SIMD instruction set for accelerating media, DSP, and matrix/vector math on Cortex-A processors."),
    ("cpu", "CPU", "A CPU (Central Processing Unit) fetches, decodes, and executes instructions using arithmetic logic units, registers, and caches."),
    ("gpu", "GPU", "A GPU (Graphics Processing Unit) contains thousands of parallel cores optimized for graphics rendering and matrix/AI workloads."),
    ("ram", "RAM (Random-Access Memory)", "RAM is fast, volatile working memory storing active programs and data; its contents are cleared when power is removed."),
    ("rom", "ROM (Read-Only Memory)", "ROM is non-volatile memory storing permanent firmware or bootloader code retained without power."),
    ("emmc", "eMMC", "eMMC (embedded MultiMediaCard) is soldered NAND flash storage combining flash chips and a controller inside mobile and IoT devices."),
    ("nvme", "NVMe", "NVMe is a low-latency storage interface protocol connecting SSDs directly over PCIe lanes."),
    ("i2c", "I²C", "I²C is a synchronous two-wire serial bus (SDA and SCL) used to connect low-speed sensors, LED drivers, and chips on a PCB."),
    ("spi", "SPI", "SPI (Serial Peripheral Interface) is a full-duplex synchronous serial bus using clock, MOSI, MISO, and chip-select wires."),
    ("uart", "UART", "UART is an asynchronous serial interface transmitting data frame-by-frame over TX and RX lines, commonly used for debug consoles."),
    ("gpio", "GPIO", "GPIO (General-Purpose Input/Output) pins are programmable digital pins on microcontrollers or SoCs for reading signals or driving peripherals."),
    ("compiler", "Compiler", "A compiler translates source code into machine code or bytecode before execution, applying optimizations ahead of time."),
    ("interpreter", "Interpreter", "An interpreter executes source code or bytecode directly step-by-step at runtime without producing a standalone native binary."),
    ("elf", "ELF (Executable and Linkable Format)", "ELF is the standard binary file format for executables, shared libraries, and object files on Linux and most Unix-like systems."),
    ("api", "API", "An API (Application Programming Interface) defines a contract of functions, protocols, or endpoints allowing software components to communicate."),
    ("git", "Git", "Git is a distributed version-control system created by Linus Torvalds in 2005 for tracking source-code history via content-addressed commits."),
    ("docker", "Docker", "Docker packages applications and dependencies into lightweight OS-level containers sharing the host Linux kernel."),
    ("kubernetes", "Kubernetes", "Kubernetes is an open-source container orchestration platform automating deployment, scaling, networking, and healing of workloads."),
    ("acid", "ACID (databases)", "ACID stands for Atomicity, Consistency, Isolation, and Durability — four guarantees ensuring reliable database transactions."),
    ("cap theorem", "CAP theorem", "The CAP theorem states a distributed data store can guarantee at most two of Consistency, Availability, and Partition tolerance simultaneously."),
    ("hash table", "Hash table", "A hash table maps keys to values via a hash function into bucket arrays, achieving average O(1) lookup, insert, and delete."),
    ("b-tree", "B-tree", "A B-tree is a self-balancing multi-way search tree keeping sorted keys on disk or flash with O(log n) reads and low tree height."),
    ("binary search", "Binary search", "Binary search locates a target inside a sorted array in O(log n) time by halving the remaining search range each step."),
    ("quicksort", "Quicksort", "Quicksort is a divide-and-conquer sorting algorithm with O(n log n) average time, O(n²) worst case, and low memory overhead."),
    ("mergesort", "Merge sort", "Merge sort is a stable divide-and-conquer sorting algorithm guaranteeing O(n log n) time in best, average, and worst cases."),
    ("dijkstra", "Dijkstra's algorithm", "Dijkstra's algorithm finds shortest paths from a source node in a graph with non-negative edge weights in O((V + E) log V) time using a min-heap."),
    ("turing machine", "Turing machine", "A Turing machine is an abstract mathematical model of computation proposed by Alan Turing in 1936 using an infinite tape and state table."),
    ("shannon entropy", "Shannon entropy", "Shannon entropy measures average information or uncertainty per symbol in bits: H = −Σ p(x) log₂ p(x)."),
    ("lz4", "LZ4", "LZ4 is a lossless, byte-aligned LZ77 compression algorithm engineered for extremely fast decompression speeds (often gigabytes per second)."),
    ("brotli", "Brotli", "Brotli is a lossless compression format combining LZ77, Huffman coding, and a static dictionary, widely used for HTTP content encoding."),
    ("gzip", "gzip", "gzip is a lossless file compression utility and format based on the DEFLATE algorithm (LZ77 + Huffman coding)."),
    ("http 404", "HTTP 404 Not Found", "HTTP status 404 means the server understood the request but could not find the requested resource."),
    ("http 500", "HTTP 500 Internal Server Error", "HTTP status 500 indicates an unexpected server-side failure prevented fulfilling the request."),
    ("http 502", "HTTP 502 Bad Gateway", "HTTP status 502 means a gateway or proxy received an invalid response from an upstream server."),
    ("http 429", "HTTP 429 Too Many Requests", "HTTP status 429 signals that the client has exceeded the server's rate limit and should back off before retrying."),

    # High-precision classic timeless facts (protect against weak/missing simple-wiki leads)
    ("1984", "Nineteen Eighty-Four (1984)", "Nineteen Eighty-Four (1984) is a dystopian novel written by George Orwell and published in 1949, depicting totalitarian surveillance under Big Brother."),
    ("nineteen eighty-four", "Nineteen Eighty-Four (1984)", "Nineteen Eighty-Four is a dystopian novel written by George Orwell in 1949, introducing concepts such as Big Brother, Newspeak, and Thoughtcrime."),
    ("telephone", "Telephone", "The telephone transmits human voice over distances; Alexander Graham Bell received the first U.S. patent and invented the practical telephone in 1876."),
    ("light bulb", "Incandescent light bulb", "An incandescent light bulb produces light by heating a filament with electricity; Thomas Edison patented the first commercially practical bulb in 1879."),
    ("printing press", "Printing press", "The movable-type printing press was invented by Johannes Gutenberg around 1440 in Mainz, Germany, revolutionizing literacy and mass publishing."),
    ("penicillin", "Penicillin", "Penicillin is the first widely used antibiotic, discovered by Scottish scientist Alexander Fleming in 1928 from Penicillium mold."),
    ("dna", "DNA (Deoxyribonucleic acid)", "DNA is the double-helix molecule carrying genetic instructions for living organisms; its structure was identified in 1953 by Watson, Crick, Franklin, and Wilkins."),
    ("rna", "RNA (Ribonucleic acid)", "RNA is a single-stranded nucleic acid essential in coding, decoding, regulation, and expression of genes alongside DNA."),
    ("photosynthesis", "Photosynthesis", "Photosynthesis is the process by which plants, algae, and cyanobacteria convert light energy, water, and carbon dioxide into glucose and oxygen."),
    ("osmosis", "Osmosis", "Osmosis is the passive net movement of solvent (usually water) molecules across a semipermeable membrane from lower to higher solute concentration."),
    ("mitosis", "Mitosis", "Mitosis is eukaryotic cell division producing two genetically identical daughter cells for growth and tissue repair."),
    ("meiosis", "Meiosis", "Meiosis is a two-stage cell division producing four haploid gametes (sperm or egg cells) with half the parent chromosome count."),
    ("gravity", "Gravity", "Gravity is the attractive interaction between objects with mass or energy; described by Newton's law (1687) and Einstein's general relativity (1915)."),
    ("general relativity", "General relativity", "Albert Einstein's 1915 theory of general relativity describes gravity not as a force, but as the curvature of spacetime caused by mass and energy."),
    ("special relativity", "Special relativity", "Albert Einstein's 1905 theory of special relativity established that physics is identical in inertial frames and light speed c is constant, yielding E = mc²."),
    ("quantum mechanics", "Quantum mechanics", "Quantum mechanics is the fundamental theory of physics at atomic and subatomic scales, where energy and angular momentum are quantized."),
    ("world wide web", "World Wide Web", "The World Wide Web is a system of interlinked hypertext documents accessed over the internet, invented by Tim Berners-Lee in 1989 at CERN."),
    ("mona lisa", "Mona Lisa", "The Mona Lisa is a half-length portrait painting by Italian Renaissance artist Leonardo da Vinci, begun around 1503 and displayed at the Louvre in Paris."),
    ("starry night", "The Starry Night", "The Starry Night is an oil-on-canvas painting created by Vincent van Gogh in June 1889, held at the Museum of Modern Art in New York."),
    ("hamlet", "Hamlet", "Hamlet is a tragedy written by William Shakespeare around 1599–1601 about Prince Hamlet avenging his father's murder in Denmark."),
    ("macbeth", "Macbeth", "Macbeth is a tragedy written by William Shakespeare around 1606 depicting a Scottish general whose ambition drives him to murder King Duncan."),
    ("romeo and juliet", "Romeo and Juliet", "Romeo and Juliet is a tragedy written by William Shakespeare early in his career (c. 1597) about two star-crossed lovers in Verona."),
    ("world war i", "World War I", "World War I (1914–1918) was a global conflict centered in Europe pitting the Allies against the Central Powers."),
    ("world war ii", "World War II", "World War II (1939–1945) was the deadliest conflict in history, fought between the Allies and the Axis powers."),
    ("apollo 11", "Apollo 11", "Apollo 11 was the NASA spaceflight that landed the first humans on the Moon on July 20, 1969, with Neil Armstrong and Buzz Aldrin."),
]


def build_structured_pack() -> Dict[str, Tuple[str, str]]:
    out: Dict[str, Tuple[str, str]] = {}
    for z, sym, name, mass, cat, note in ELEMENTS:
        key = normalize_key(name)
        art = "an" if cat[0].lower() in "aeiou" else "a"
        snip = (
            f"{name} (symbol {sym}) is {art} {cat} with atomic number {z} "
            f"and standard atomic mass {mass} u. {note}"
        )
        out[key] = (name, truncate_utf8_bytes(snip, BFIX_MAX_SNIP_LEN))
    for raw_key, title, snip in STRUCTURED_FACTS:
        key = normalize_key(raw_key)
        if key:
            out[key] = (truncate_utf8_bytes(title, BFIX_MAX_TITLE_LEN),
                        truncate_utf8_bytes(snip, BFIX_MAX_SNIP_LEN))
    return out


# ---------------------------------------------------------------------------
# Simple English Wikipedia cleaning & filtering
# ---------------------------------------------------------------------------

_BAD_TITLE_PREFIXES = (
    "list of ", "index of ", "timeline of ", "outline of ", "glossary of ",
    "category:", "template:", "wikipedia:", "portal:", "file:", "help:",
    "module:", "mediawiki:", "bibliography of ", "discography of ",
)

_DISAMBIG_SNIP_PATTERNS = (
    "may refer to", "can refer to", "might refer to", "could refer to",
    "may mean", "can mean", "is a disambiguation", "refers to several",
    "is the name of several", "is a name given to", "is a surname",
    "is a given name", "is a village in", "is a commune in",
    "is a municipality in", "is a parish in",
)

_MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
_DATE_TITLE_RE = re.compile(
    rf"^(?:\d{{1,4}}(?:\s*(?:BC|BCE|AD|CE|s))?|\d+(?:st|nd|rd|th)\s+century(?:\s+BC|\s+BCE)?|{_MONTHS}(?:\s+\d{{1,2}})?)$",
    re.IGNORECASE,
)
_PAREN_TITLE_RE = re.compile(r"^(.*?)\s*\(([^)]+)\)\s*$")
_EMPTY_PARENS_RE = re.compile(r"\(\s*[,;:\s]*\)")
_MULTI_WS_RE = re.compile(r"\s+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WIKI_NOISE_RE = re.compile(r"\s*(?:Listen|listen)\s*;?\s*")


def is_clean_title(title: str) -> bool:
    t = title.strip()
    if len(t) < 2 or len(t.encode("utf-8")) > BFIX_MAX_TITLE_LEN:
        return False
    tl = t.lower()
    if tl.endswith("(disambiguation)"):
        return False
    for pfx in _BAD_TITLE_PREFIXES:
        if tl.startswith(pfx):
            return False
    if _DATE_TITLE_RE.match(t):
        return False
    return True


def clean_wiki_lead(text: str) -> Optional[str]:
    if not text:
        return None
    # Split paragraphs, drop empty / header lines
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paras:
        return None
    lead = paras[0]
    if len(lead) < 60 and len(paras) > 1 and not paras[1].startswith("=="):
        lead = lead + " " + paras[1]
    # Remove any section heading leakage
    lead = lead.split("\n==")[0]
    lead = lead.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    # Clean stray empty parens, audio markers, wiki spacing
    lead = _WIKI_NOISE_RE.sub(" ", lead)
    lead = _EMPTY_PARENS_RE.sub("", lead)
    lead = re.sub(r"\(\s*;\s*", "(", lead)
    lead = re.sub(r";\s*\)", ")", lead)
    lead = re.sub(r"\(\s+", "(", lead)
    lead = re.sub(r"\s+\)", ")", lead)
    lead = re.sub(r"\s+([,.;:!?])", r"\1", lead)
    lead = _MULTI_WS_RE.sub(" ", lead).strip()

    low = lead.lower()
    if len(lead) < 40:
        return None
    for pat in _DISAMBIG_SNIP_PATTERNS:
        if pat in low[:160]:
            return None

    # Pick first 1-2 clean sentences up to BFIX_MAX_SNIP_LEN bytes
    sents = _SENT_SPLIT_RE.split(lead)
    chosen = sents[0].strip()
    if len(chosen.encode("utf-8")) < 120 and len(sents) > 1:
        cand = chosen + " " + sents[1].strip()
        if len(cand.encode("utf-8")) <= BFIX_MAX_SNIP_LEN:
            chosen = cand
    if len(chosen.encode("utf-8")) > BFIX_MAX_SNIP_LEN:
        cut = truncate_utf8_bytes(chosen, BFIX_MAX_SNIP_LEN - 1)
        # Prefer ending on a clean sentence or word boundary
        last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        if last_dot >= 80:
            chosen = cut[: last_dot + 1].strip()
        else:
            last_sp = cut.rfind(" ")
            if last_sp >= 60:
                cut = cut[:last_sp].rstrip(" ,;:-")
            chosen = cut + "…"
    if len(chosen) < 35:
        return None
    return chosen


def load_simple_wiki(max_articles: int, progress_every: int = 20000) -> Tuple[List[Tuple[str, str, str]], int]:
    """Stream wikimedia/wikipedia 20231101.simple. Returns (items, scanned)."""
    from datasets import load_dataset  # type: ignore

    print(f"Streaming wikimedia/wikipedia (20231101.simple) up to {max_articles:,} clean articles...", flush=True)
    ds = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True)
    items: List[Tuple[str, str, str]] = []  # (title, norm_key, snippet)
    scanned = 0
    t0 = time.monotonic()

    for row in ds:
        scanned += 1
        title = (row.get("title") or "").strip()
        if not is_clean_title(title):
            continue
        snip = clean_wiki_lead(row.get("text") or "")
        if not snip:
            continue
        key = normalize_key(title)
        if not key or len(key) < 2:
            continue
        items.append((title, key, snip))
        if len(items) % progress_every == 0:
            dt = time.monotonic() - t0
            print(f"  kept {len(items):,} / scanned {scanned:,} ({dt:.1f}s)", flush=True)
        if len(items) >= max_articles:
            break

    dt = time.monotonic() - t0
    print(f"Finished Simple Wikipedia stream: kept {len(items):,} / scanned {scanned:,} in {dt:.1f}s", flush=True)
    del ds
    return items, scanned


# ---------------------------------------------------------------------------
# BFIX v1 packing and writing
# ---------------------------------------------------------------------------

def serialize_entry(key_b: bytes, title_b: bytes, snip_b: bytes) -> bytes:
    return (
        struct.pack("<B", len(key_b))
        + key_b
        + struct.pack("<B", len(title_b))
        + title_b
        + struct.pack("<H", len(snip_b))
        + snip_b
    )


def write_bfix(
    out_path: str,
    entries: Dict[str, Tuple[str, str]],
    max_block_raw: int = DEFAULT_BLOCK_RAW,
    use_python_lz4: bool = False,
) -> dict:
    # Sort keys alphabetically before packing blocks so related articles share LZ4 dictionary context!
    sorted_keys = sorted(entries.keys())
    raw_blocks: List[bytes] = []
    block_records: List[Tuple[int, int, int]] = []  # (comp_offset, comp_size, raw_size)
    # entry_loc maps norm_key -> (block_id, entry_off, entry_len)
    entry_locs: List[Tuple[int, str, int, int, int]] = []  # (hash64, norm_key, blk_id, off, len)

    cur_buf = bytearray()
    cur_blk_id = 0
    total_raw_bytes = 0
    skipped = 0

    for k in sorted_keys:
        title, snip = entries[k]
        kb = k.encode("utf-8")
        tb = title.encode("utf-8")
        sb = snip.encode("utf-8")
        if not kb or len(kb) > BFIX_MAX_KEY_LEN or len(tb) > 255 or len(sb) > 65535:
            skipped += 1
            continue
        blob = serialize_entry(kb, tb, sb)
        if len(blob) > max_block_raw:
            skipped += 1
            continue
        if cur_buf and len(cur_buf) + len(blob) > max_block_raw:
            raw_blocks.append(bytes(cur_buf))
            total_raw_bytes += len(cur_buf)
            cur_buf = bytearray()
            cur_blk_id += 1
        off = len(cur_buf)
        cur_buf.extend(blob)
        h = fnv1a_64(kb)
        entry_locs.append((h, k, cur_blk_id, off, len(blob)))

    if cur_buf:
        raw_blocks.append(bytes(cur_buf))
        total_raw_bytes += len(cur_buf)

    # Sort index records ascending by key_hash64 (deterministic tie-break by normalized key).
    entry_locs.sort(key=lambda x: (x[0], x[1]))

    num_entries = len(entry_locs)
    num_blocks = len(raw_blocks)

    index_offset = BFIX_HEADER_SIZE
    block_table_offset = index_offset + num_entries * 16
    data_offset = block_table_offset + num_blocks * 16

    # Compress all blocks
    t0 = time.monotonic()
    comp_blocks: List[bytes] = []
    total_comp_bytes = 0
    uncomp_blocks = 0
    cur_file_off = data_offset
    for rb in raw_blocks:
        cb = compress_block(rb, use_python_lz4=use_python_lz4)
        if len(cb) == len(rb):
            uncomp_blocks += 1
        comp_blocks.append(cb)
        block_records.append((cur_file_off, len(cb), len(rb)))
        cur_file_off += len(cb)
        total_comp_bytes += len(cb)
    comp_ms = (time.monotonic() - t0) * 1000.0

    # Check hash collisions count for reporting
    collisions = 0
    for i in range(1, num_entries):
        if entry_locs[i][0] == entry_locs[i - 1][0]:
            collisions += 1

    # Header (64 bytes, CRC32 over bytes 0..47)
    hdr_prefix = struct.pack(
        "<4sIIIIQQQI",
        BFIX_MAGIC,
        BFIX_VERSION,
        BFIX_FLAGS,
        num_entries,
        num_blocks,
        index_offset,
        block_table_offset,
        data_offset,
        max_block_raw,
    )
    assert len(hdr_prefix) == 48
    crc = zlib.crc32(hdr_prefix) & 0xFFFFFFFF
    header = hdr_prefix + struct.pack("<I", crc) + (b"\x00" * 12)
    assert len(header) == BFIX_HEADER_SIZE

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(header)
        for h, _k, blk_id, off, elen in entry_locs:
            f.write(struct.pack("<QIHH", h, blk_id, off, elen))
        for coff, csz, rsz in block_records:
            f.write(struct.pack("<QII", coff, csz, rsz))
        for cb in comp_blocks:
            f.write(cb)
    os.replace(tmp_path, out_path)

    file_size = os.path.getsize(out_path)
    ratio = (total_raw_bytes / total_comp_bytes) if total_comp_bytes else 1.0
    return {
        "out_path": out_path,
        "num_entries": num_entries,
        "num_blocks": num_blocks,
        "uncomp_blocks": uncomp_blocks,
        "skipped": skipped,
        "hash_collisions": collisions,
        "raw_bytes": total_raw_bytes,
        "comp_bytes": total_comp_bytes,
        "ratio": ratio,
        "index_bytes": num_entries * 16,
        "block_table_bytes": num_blocks * 16,
        "file_size": file_size,
        "comp_ms": comp_ms,
        "compressor": "python-lz4" if (use_python_lz4 or _lz4_block is None) else "lz4.block",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build BFIX v1 offline encyclopedia index for Project Biscuit.")
    ap.add_argument("--out", default="scratch/models/biscuit-facts.bfix", help="Output .bfix file path")
    ap.add_argument("--max-wiki", type=int, default=120000, help="Max clean Simple Wikipedia articles to include")
    ap.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_RAW, help="Raw LZ4 block size in bytes")
    ap.add_argument("--skip-wiki", action="store_true", help="Pack only structured reference pack")
    ap.add_argument("--python-lz4", action="store_true", help="Force pure-Python LZ4 compressor")
    args = ap.parse_args()

    if args.block_size < 1024 or args.block_size > 65536:
        print("ERROR: --block-size must be in [1024, 65536]", file=sys.stderr)
        return 1

    entries = build_structured_pack()
    n_struct = len(entries)
    print(f"Structured reference pack: {n_struct:,} entries", flush=True)

    unique_titles = set(v[0] for v in entries.values())
    n_wiki_added = 0
    n_aliases_added = 0

    if not args.skip_wiki and args.max_wiki > 0:
        wiki_items, _scanned = load_simple_wiki(args.max_wiki)
        plain_items: List[Tuple[str, str, str]] = []
        paren_items: List[Tuple[str, str, str, str]] = []

        for title, key, snip in wiki_items:
            m = _PAREN_TITLE_RE.match(title)
            if m:
                base_raw = m.group(1).strip()
                paren_items.append((title, key, snip, base_raw))
            else:
                plain_items.append((title, key, snip))

        # Pass 1: non-parenthesized primary titles
        for title, key, snip in plain_items:
            if key not in entries:
                entries[key] = (title, snip)
                unique_titles.add(title)
                n_wiki_added += 1

        # Pass 2: parenthesized titles (and stripped alias only if base key unclaimed)
        for title, key, snip, base_raw in paren_items:
            if key not in entries:
                entries[key] = (title, snip)
                unique_titles.add(title)
                n_wiki_added += 1
            if "+" not in base_raw and "#" not in base_raw:
                alias = normalize_key(base_raw)
                if alias and len(alias) >= 2 and alias not in entries:
                    entries[alias] = (title, snip)
                    n_aliases_added += 1

    print(
        f"Total merged: {len(entries):,} keys ({len(unique_titles):,} unique titles: "
        f"{n_struct:,} structured, {n_wiki_added:,} wiki, {n_aliases_added:,} aliases)",
        flush=True,
    )

    stats = write_bfix(
        args.out,
        entries,
        max_block_raw=args.block_size,
        use_python_lz4=args.python_lz4,
    )
    print(
        f"Wrote {stats['out_path']}: {stats['file_size'] / (1024 * 1024):.2f} MiB "
        f"({stats['file_size']:,} bytes) | entries={stats['num_entries']:,} "
        f"blocks={stats['num_blocks']:,} (uncomp={stats['uncomp_blocks']}) "
        f"collisions={stats['hash_collisions']} | "
        f"raw={stats['raw_bytes'] / (1024 * 1024):.2f} MiB -> "
        f"comp={stats['comp_bytes'] / (1024 * 1024):.2f} MiB "
        f"(ratio={stats['ratio']:.2f}x, {stats['compressor']}, {stats['comp_ms']:.0f} ms) | "
        f"index={stats['index_bytes'] / (1024 * 1024):.2f} MiB "
        f"btbl={stats['block_table_bytes'] / 1024:.1f} KiB",
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    if not args.skip_wiki:
        # HF datasets streaming prefetch threads can stall interpreter exit after early break.
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
