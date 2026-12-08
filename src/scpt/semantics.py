"""PCB semantic tagger: parts, nets, pins, functional domains, and parent-child links.

Assigns domain-aware roles and confidence scores to every component, net, and
pad in a SCPT ``PcbDesign`` dict using:
  - Reference designator prefixes (J, F, D, Y, H, U, C, L, SW, LED, ...)
  - Value strings (including capacitance parsing for decoupling vs bulk caps)
  - Footprint library names & geometry (e.g. pad-free antenna overhang on RF modules)
  - Net names, netclasses, ground-domain splits (AGND / DGND / PGND), HV / HS flags
  - Schematic pin types & pin names surfaced by ``pcb_parser`` / ``kicad_parser``

Pure Python, deterministic, and fast (~1–3 ms per board) so it can be shared
across the GNN encoder, live pair features, hard action mask, parent-first
placement ordering, soft rule costs, and per-rule evaluation scorecard.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Canonical role & domain vocabularies (fixed order for GNN one-hot features)
# ---------------------------------------------------------------------------

PART_ROLES: tuple[str, ...] = (
    "ic",             # 0: MCU, FPGA, ADC, op-amp, transceiver, driver
    "regulator",      # 1: LDO, buck/boost converter, PMIC
    "rf_module",      # 2: ESP32/WROOM, nRF, LoRa, BLE, GPS, antenna
    "connector",      # 3: USB, RJ45, headers, JST, barrel jacks, SD, SMA
    "esd_tvs",        # 4: ESD array, TVS diode, varistor
    "fuse",           # 5: fuse, polyfuse / PTC
    "decap",          # 6: small decoupling capacitor (power <-> ground)
    "bulk_cap",       # 7: bulk / reservoir / electrolytic capacitor
    "crystal",        # 8: crystal, oscillator, resonator
    "inductor",       # 9: power inductor, choke, ferrite bead
    "led_button",     # 10: LED, tactile switch, button, rotary encoder
    "display",        # 11: OLED, LCD, TFT, e-paper display
    "mechanical",     # 12: mounting hole, fiducial, mechanical stand-off
    "passive",        # 13: general resistor, signal cap, diode, transistor
)
PART_ROLE_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(PART_ROLES)}

DOMAINS: tuple[str, ...] = ("digital", "analog", "power", "rf")
DOMAIN_TO_IDX: dict[str, int] = {d: i for i, d in enumerate(DOMAINS)}

GROUND_DOMAINS: tuple[str, ...] = ("none", "gnd", "agnd", "dgnd", "pgnd")

PIN_ROLES: tuple[str, ...] = ("signal", "ic_power", "ic_ground", "connector_pin")
PIN_ROLE_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(PIN_ROLES)}

# Default roles treated as enclosure-fixed when `lock_mechanical_parts=True`.
DEFAULT_LOCKED_ROLES: tuple[str, ...] = ("mechanical", "display", "connector")


# ---------------------------------------------------------------------------
# Compiled regexes
# ---------------------------------------------------------------------------

_REF_PREFIX_RE = re.compile(r"^([A-Za-z]+)")

_AGND_RE = re.compile(r"(?i)(^|[/_\-])(agnd|avss|gnda|vssa|gnd_a|gnd_ana|analog_gnd)($|[/_\-])")
_PGND_RE = re.compile(r"(?i)(^|[/_\-])(pgnd|gndp|gnd_p|gnd_pwr|pwr_gnd|power_gnd)($|[/_\-])")
_DGND_RE = re.compile(r"(?i)(^|[/_\-])(dgnd|dvss|gndd|vssd|gnd_d|gnd_dig|digital_gnd)($|[/_\-])")
_POWER_RAIL_RE = re.compile(
    r"(?i)(^|[/_\-])(p\d+v\d*|vcc|vdd|avdd|dvdd|vbus|vbat|vin|vsys|vref|3v3|5v|5v0|1v8|2v5|12v|24v|28v|\+\d+v\d*)($|[/_\-])"
)

_HIGH_SPEED_NET_RE = re.compile(
    r"(?i)(^|[/_\-])(clk|sclk|mclk|pclk|bclk|lrclk|xtal|osc|usb|d\+|d\-|dp|dm|eth|rmii|rgmii|mdio|"
    r"txp|txn|rxp|rxn|mipi|csi|dsi|hdmi|lvds|spi|qspi|sdio|ddr|canh|canl|rf|ant|swdio|swclk)"
)
_HIGH_VOLTAGE_NET_RE = re.compile(
    r"(?i)(^|[/_\-])(mains|ac_l|ac_n|ac_in|ac_line|ac_neut|230v|220v|120v|110v|"
    r"hv|hv_|high_v|poe|vpoe|48v|36v|24v|vbus_hv|pack\+|pack\-|vpack|relay_com|relay_no|relay_nc|triac|coil_hv)"
)
_ANALOG_NET_RE = re.compile(
    r"(?i)(^|[/_\-])(agnd|avdd|avcc|avss|vref|aref|ain|adc|dac|opamp|amp_|mic|audio|spk|"
    r"ecg|emg|eeg|bio|sense|isns|vsns|shunt|therm|ntc|rtd|tc_|afe|pga|loadcell|strain|ina_|v_sense)"
)
_SWITCHING_NET_RE = re.compile(
    r"(?i)(^|[/_\-])(sw\d*|lx\d*|ph\d*|phase|bst|boot|buck|boost|ind_|pwm_drv|gate_h|gate_l|drv_)"
)
_RF_NET_RE = re.compile(r"(?i)(^|[/_\-])(rf|rf_|ant|ant_|wifi|ble|lora|gnss|gps_in|coax|50ohm)")

_REGULATOR_RE = re.compile(
    r"(?i)(ams1117|lm1117|lm25\d|lm26\d|lm78\d|lm79\d|lm317|tps5\d|tps6\d|tps7\d|tps2\d|"
    r"mp15\d|mp23\d|mp24\d|ap2112|ap2114|me6211|mcp17\d|xc6206|mt3608|xl40\d|xl60\d|"
    r"rt90\d|mic52\d|sy80\d|lmr\d|ltc3\d|adp\d|tlv7\d|tlv6\d|ncp1117|ld1117|reg1117|"
    r"buck|boost|ldo|regulator|dcdc|pmic|vreg|step.?down|step.?up|power_supply)"
)
_RF_MODULE_RE = re.compile(
    r"(?i)(esp32|esp8266|esp-12|esp-01|wroom|wrover|esp-c3|esp-s2|esp-s3|"
    r"nrf5\d|nrf24|rf_module|antenna|sx12\d|lora|cc1101|cc25\d|hc-05|rn48\d|"
    r"sim800|sim7000|ublox|neo-6|neo-m8|u\.fl|ufl|sma_|rfm95|rfm69|rn2483)"
)
_ESD_TVS_RE = re.compile(
    r"(?i)(tvs|esd|usblc|pesd|prtr5|tpd[1-9]|smbj|smaj|smf\d|sp05|srv05|dt1042|"
    r"tclamp|rclamp|bav99|pgb1|varistor|mov|suppressor|sn65220|ip4220|nup2105|cdsot23)"
)
_FUSE_RE = re.compile(
    r"(?i)(fuse|polyfuse|ptc|pptc|mf-msmf|mf-nsmf|0zcm|littelfuse|resettable)"
)
_CONNECTOR_FP_RE = re.compile(
    r"(?i)(connector|usb|rj45|ethernet|magjack|hanrun|header|pinheader|pin_header|"
    r"jack|barrel|terminal|sd_card|microsd|hdmi|jst|molex|xt30|xt60|screw|socket|"
    r"fpc|ffc|din_|db9|bnc|sma_|card_edge|pico_smd|feather|arduino_uno|shield)"
)
_EXTERNAL_EDGE_IO_RE = re.compile(
    r"(?i)(usb|rj45|ethernet|magjack|hanrun|hdmi|sd_card|micro_?sd|sd-card|barrel|"
    r"audio|jack|trs|trrs|sma|bnc|din|db9|xt30|xt60|rj11|rj12|assmann|card_edge|"
    r"dc_power|power_jack|coax|u\.fl|ufl|sim_card|type.?c|micro.?b|mini.?b)"
)
_CRYSTAL_RE = re.compile(
    r"(?i)(crystal|xtal|oscillator|resonator|hc49|abm\d|ecs-|32\.768|32\.768k|"
    r"\b\d+(\.\d+)?\s*mhz\b)"
)
_INDUCTOR_RE = re.compile(r"(?i)(inductor|choke|ferrite|coil|srn\d|cdrh|xal\d|nrs\d)")
_LED_BUTTON_RE = re.compile(
    r"(?i)(led|neopixel|ws2812|sk6812|apa102|switch|tact|button|pushbutton|encoder|rotary|potentiometer|trimpot)"
)
_DISPLAY_RE = re.compile(
    r"(?i)(oled|lcd|tft|epaper|e-paper|eink|ssd1306|sh1106|st7789|st7735|ili9341|display|screen|7segment)"
)
_MECHANICAL_RE = re.compile(
    r"(?i)(mountinghole|mounting_hole|fiducial|standoff|tooling|m2\.5|m3_|m2_|m4_)"
)
_ANALOG_PART_RE = re.compile(
    r"(?i)(opamp|op-amp|ina\d|ads1\d|mcp3\d|opa\d|tl07\d|tl08\d|lm358|lm324|ne5532|"
    r"max3185|ad8\d|ad7\d|ad6\d|adc|dac|bioamp|ecg|audio|mic|amplifier|comparator|lm393|hx711)"
)
_BULK_CAP_FP_RE = re.compile(r"(?i)(cp_|electrolytic|tantalum|radial|c_elec|1206|1210|2220|case_[bcd])")
_CAP_VALUE_RE = re.compile(
    r"(?i)^\s*(\d+(?:\.\d+)?)\s*(p|n|u|µ|μ|m)?\s*f?\s*(?:$|[\s/_\-,])"
)
_CAP_SHORTHAND_RE = re.compile(r"(?i)^\s*(\d+)([pnuµμ])(\d+)\s*$")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NetSemantics:
    net_idx: int
    name: str
    role: str                    # power | ground | signal | unknown
    ground_domain: str           # none | gnd | agnd | dgnd | pgnd
    is_power_rail: bool
    is_high_speed: bool
    is_high_voltage: bool
    is_analog: bool
    is_switching: bool
    is_rf: bool
    clearance_mm: float
    confidence: float


@dataclass(frozen=True)
class AntennaKeepoutSpec:
    """Local-frame antenna overhang box + outward facing unit normal for an RF module."""
    local_box: tuple[float, float, float, float]  # (x0, y0, x1, y1) in local frame
    outward_normal: tuple[float, float]           # unit normal pointing out of antenna end
    front_clearance_mm: float = 5.0


@dataclass(frozen=True)
class ComponentSemantics:
    comp_idx: int
    ref_des: str
    role: str                    # element of PART_ROLES
    role_confidence: float
    domain: str                  # element of DOMAINS
    domain_confidence: float
    is_edge_part: bool           # prefers/requires board perimeter
    is_mechanical_locked: bool   # enclosure-fixed candidate (mounting/fiducial/display/ext connector)
    capacitance_uf: float | None
    has_high_voltage: bool
    has_high_speed: bool
    max_netclass_clearance_mm: float = 0.15
    antenna_keepout: AntennaKeepoutSpec | None = None


@dataclass(frozen=True)
class PinSemantics:
    comp_idx: int
    pad_idx: int
    pin_role: str                # element of PIN_ROLES
    confidence: float


@dataclass(frozen=True)
class DecapLink:
    cap_idx: int
    power_net_idx: int
    parent_ic_indices: tuple[int, ...]
    parent_power_pads: tuple[tuple[int, int], ...]  # (ic_idx, pad_idx) on same power rail


@dataclass(frozen=True)
class BulkCapLink:
    cap_idx: int
    power_net_idx: int
    parent_indices: tuple[int, ...]                 # regulator or power-entry connector


@dataclass(frozen=True)
class ProtectionLink:
    prot_idx: int
    connector_idx: int
    net_idx: int
    connector_pad_idx: int
    downstream_ic_indices: tuple[int, ...]


@dataclass(frozen=True)
class CrystalLink:
    crystal_idx: int
    parent_ic_idx: int
    ic_pad_indices: tuple[int, ...]


@dataclass
class DesignSemantics:
    components: list[ComponentSemantics]
    nets: list[NetSemantics]
    pins: dict[tuple[int, int], PinSemantics]
    decap_links: list[DecapLink] = field(default_factory=list)
    bulk_cap_links: list[BulkCapLink] = field(default_factory=list)
    protection_links: list[ProtectionLink] = field(default_factory=list)
    crystal_links: list[CrystalLink] = field(default_factory=list)
    diff_pair_links: list[tuple[int, int]] = field(default_factory=list)
    # Parent -> ordered children for parent-first placement scheduling
    parent_to_children: dict[int, list[int]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_capacitance_uf(value: str) -> float | None:
    """Parse common capacitor value strings into microfarads (µF), or None."""
    if not value:
        return None
    s = value.strip()
    # Shorthand like "4u7", "100n0", "2n2", "22p0"
    m = _CAP_SHORTHAND_RE.match(s)
    if m:
        num = float(f"{m.group(1)}.{m.group(3)}")
        unit = m.group(2).lower()
        scale = {"p": 1e-6, "n": 1e-3, "u": 1.0, "µ": 1.0, "μ": 1.0}.get(unit, 1.0)
        return num * scale

    m = _CAP_VALUE_RE.match(s)
    if m:
        num = float(m.group(1))
        unit = (m.group(2) or "").lower()
        if unit == "p":
            return num * 1e-6
        if unit == "n":
            return num * 1e-3
        if unit in ("u", "µ", "μ"):
            return num
        if unit == "m":
            return num * 1e3
        # Bare 3-digit EIA code (e.g. "104" = 0.1 uF, "105" = 1 uF, "106" = 10 uF)
        if s.isdigit() and len(s) == 3:
            mant = int(s[:2])
            exp = int(s[2])
            if exp <= 7:
                return mant * (10.0 ** exp) * 1e-6
    return None


def _ref_prefix(ref_des: str) -> str:
    base = (ref_des or "").split("#", 1)[0].strip()
    m = _REF_PREFIX_RE.match(base)
    return m.group(1).upper() if m else ""


def _derive_rf_antenna_keepout(comp: dict[str, Any]) -> AntennaKeepoutSpec | None:
    """Derive local-frame antenna overhang box + outward normal for RF modules.

    Modules like ESP32-WROOM / ESP-12 / nRF have pads on 3 sides and a pad-free
    PCB-trace antenna extending out the 4th side of the courtyard. We detect the
    dominant pad-free margin (> 2.5 mm beyond pads) and project a keepout zone.
    """
    fp = comp.get("footprint", {})
    cpts = fp.get("courtyard", {}).get("points", [])
    pads = fp.get("pads", [])
    if not cpts or len(pads) < 4:
        return None
    cxs = [float(p[0]) for p in cpts]
    cys = [float(p[1]) for p in cpts]
    cx0, cx1 = min(cxs), max(cxs)
    cy0, cy1 = min(cys), max(cys)
    pxs = [float(p["local_pos"][0]) for p in pads if "local_pos" in p]
    pys = [float(p["local_pos"][1]) for p in pads if "local_pos" in p]
    if not pxs or not pys:
        return None
    px0, px1 = min(pxs), max(pxs)
    py0, py1 = min(pys), max(pys)

    # Measure pad-free overhang on each of the 4 sides of the footprint.
    margins = [
        (px0 - cx0, (-1.0, 0.0), (cx0, cy0, px0, cy1)),  # left (-x)
        (cx1 - px1, (1.0, 0.0), (px1, cy0, cx1, cy1)),   # right (+x)
        (py0 - cy0, (0.0, -1.0), (cx0, cy0, cx1, py0)),  # top (-y)
        (cy1 - py1, (0.0, 1.0), (cx0, py1, cx1, cy1)),   # bottom (+y)
    ]
    best_margin, normal, box = max(margins, key=lambda item: item[0])
    if best_margin < 2.5:
        return None
    return AntennaKeepoutSpec(local_box=box, outward_normal=normal, front_clearance_mm=5.0)


def _is_near_expert_edge(comp_idx: int, design: dict[str, Any], tol_mm: float = 4.0) -> bool:
    """Return True if the component's expert courtyard sits within `tol_mm` of the board outline."""
    positions = design.get("placement", {}).get("positions", [])
    if comp_idx >= len(positions) or positions[comp_idx] is None:
        return False
    p = positions[comp_idx]
    px, py = float(p["position"][0]), float(p["position"][1])
    rot_deg = float(p.get("rotation_deg", 0.0))
    bounds = design.get("board", {}).get("bounds", {})
    bx, by = float(bounds.get("x", 0.0)), float(bounds.get("y", 0.0))
    bw, bh = float(bounds.get("w", 0.0)), float(bounds.get("h", 0.0))
    if bw <= 0.0 or bh <= 0.0:
        return False
    comp = design["components"][comp_idx]
    pts = comp.get("footprint", {}).get("courtyard", {}).get("points", [])
    if pts:
        rad = math.radians(-rot_deg)
        c, s = math.cos(rad), math.sin(rad)
        wxs = [px + pt[0] * c - pt[1] * s for pt in pts]
        wys = [py + pt[0] * s + pt[1] * c for pt in pts]
        x0, x1, y0, y1 = min(wxs), max(wxs), min(wys), max(wys)
    else:
        x0 = x1 = px
        y0 = y1 = py
    edge_dist = min(x0 - bx, (bx + bw) - x1, y0 - by, (by + bh) - y1)
    return edge_dist <= tol_mm


# ---------------------------------------------------------------------------
# Main annotator
# ---------------------------------------------------------------------------

def annotate_design_semantics(design: dict[str, Any]) -> DesignSemantics:
    """Annotate all nets, components, pins, and parent-child relationships."""
    components = design.get("components", [])
    nets = design.get("nets", [])
    netclasses = design.get("netclasses", {}) or {}

    # 1. Annotate nets
    ref_to_idx = {
        str(c.get("ref_des")): idx
        for idx, c in enumerate(components)
        if c.get("ref_des") is not None
    }

    def _resolve_pad_ref(pr: Any) -> tuple[int, int] | None:
        if not isinstance(pr, (list, tuple)) or len(pr) < 2:
            return None
        try:
            ci = int(pr[0])
        except (ValueError, TypeError):
            ci = ref_to_idx.get(str(pr[0]), -1)
        try:
            pi = int(pr[1])
        except (ValueError, TypeError):
            return None
        if 0 <= ci < len(components):
            return ci, pi
        return None

    net_sems: list[NetSemantics] = []
    comp_to_net_indices: list[list[int]] = [[] for _ in range(len(components))]
    pad_to_net_idx: dict[tuple[int, int], int] = {}

    for n_idx, net in enumerate(nets):
        name = str(net.get("name") or "")
        nc_name = str(net.get("netclass") or "Default")
        nc_info = netclasses.get(nc_name, {}) if isinstance(netclasses, dict) else {}
        clearance_mm = float(nc_info.get("clearance", 0.15)) if isinstance(nc_info, dict) else 0.15
        role = str(net.get("role") or "unknown").lower()
        base_conf = float(net.get("role_confidence", 0.5))

        # Ground split classification
        gnd_dom = "none"
        if _AGND_RE.search(name):
            gnd_dom = "agnd"
            role = "ground"
        elif _PGND_RE.search(name):
            gnd_dom = "pgnd"
            role = "ground"
        elif _DGND_RE.search(name):
            gnd_dom = "dgnd"
            role = "ground"
        elif role == "ground":
            gnd_dom = "gnd"

        if gnd_dom == "none" and role != "power" and _POWER_RAIL_RE.search(name):
            role = "power"

        is_power = role == "power"
        is_hs = bool(net.get("diff_pair_id")) or bool(_HIGH_SPEED_NET_RE.search(name)) or (
            "high" in nc_name.lower() and "speed" in nc_name.lower()
        )
        is_hv = bool(_HIGH_VOLTAGE_NET_RE.search(name)) or bool(_HIGH_VOLTAGE_NET_RE.search(nc_name)) or (
            clearance_mm >= 0.8
        )
        is_analog = (gnd_dom == "agnd") or bool(_ANALOG_NET_RE.search(name)) or ("analog" in nc_name.lower())
        is_switching = (gnd_dom == "pgnd") or bool(_SWITCHING_NET_RE.search(name))
        is_rf = bool(_RF_NET_RE.search(name)) or ("rf" in nc_name.lower().split("_"))

        conf = min(1.0, max(base_conf, 0.9 if (gnd_dom != "none" or is_power or is_hv) else 0.7 if (is_hs or is_analog or is_rf) else base_conf))
        net_sems.append(
            NetSemantics(
                net_idx=n_idx,
                name=name,
                role=role,
                ground_domain=gnd_dom,
                is_power_rail=is_power,
                is_high_speed=is_hs,
                is_high_voltage=is_hv,
                is_analog=is_analog,
                is_switching=is_switching,
                is_rf=is_rf,
                clearance_mm=clearance_mm,
                confidence=conf,
            )
        )
        for pr in net.get("pads", []):
            resolved = _resolve_pad_ref(pr)
            if resolved is not None:
                ci, pi = resolved
                if n_idx not in comp_to_net_indices[ci]:
                    comp_to_net_indices[ci].append(n_idx)
                pad_to_net_idx[(ci, pi)] = n_idx

    # 2. Annotate components
    comp_sems: list[ComponentSemantics] = []
    for c_idx, comp in enumerate(components):
        ref_des = str(comp.get("ref_des") or "")
        pref = _ref_prefix(ref_des)
        val = str(comp.get("value") or "")
        fp_name = str(comp.get("footprint_name") or "")
        blob = f"{val} {fp_name}"
        pads = comp.get("footprint", {}).get("pads", [])
        n_pads = len(pads)
        attached_nets = [net_sems[ni] for ni in comp_to_net_indices[c_idx]]
        has_power = any(ns.is_power_rail for ns in attached_nets)
        has_ground = any(ns.role == "ground" for ns in attached_nets)
        has_hv = any(ns.is_high_voltage for ns in attached_nets)
        has_hs = any(ns.is_high_speed for ns in attached_nets)
        cap_uf = parse_capacitance_uf(val) if pref == "C" else None

        # Role classification with confidence
        role = "passive"
        conf = 0.65

        if pref in ("H", "MH", "FID", "MP", "MTG") or _MECHANICAL_RE.search(blob):
            role, conf = "mechanical", 0.95
        elif pref in ("LCD", "OLED", "DISP", "TFT", "EPD") or _DISPLAY_RE.search(blob):
            role, conf = "display", 0.92
        elif pref in ("ANT", "AE") or _RF_MODULE_RE.search(blob):
            role, conf = "rf_module", 0.92
        elif pref in ("F", "PTC") or _FUSE_RE.search(blob):
            role, conf = "fuse", 0.92
        elif pref in ("TVS", "ESD", "MOV") or _ESD_TVS_RE.search(blob):
            role, conf = "esd_tvs", 0.92
        elif pref in ("Y", "XTAL", "OSC") or _CRYSTAL_RE.search(blob):
            role, conf = "crystal", 0.90
        elif pref in ("J", "P", "CON", "CN", "USB", "BT") or _CONNECTOR_FP_RE.search(fp_name):
            role, conf = "connector", 0.92
        elif pref in ("SW", "BTN", "KEY", "LED", "ENC", "POT") or (
            pref in ("D", "LD", "DS") and "led" in blob.lower()
        ) or _LED_BUTTON_RE.search(fp_name):
            role, conf = "led_button", 0.88
        elif pref in ("L", "FB", "FL") or _INDUCTOR_RE.search(fp_name):
            role, conf = "inductor", 0.88
        elif pref in ("VR", "REG") or (pref in ("U", "IC", "PS") and _REGULATOR_RE.search(blob)):
            role, conf = "regulator", 0.90
        elif pref == "C" and has_power and has_ground:
            if (cap_uf is not None and cap_uf >= 4.7) or _BULK_CAP_FP_RE.search(fp_name):
                role, conf = "bulk_cap", 0.88 if cap_uf is not None else 0.78
            else:
                role, conf = "decap", 0.90 if cap_uf is not None else 0.80
        elif pref in ("U", "IC") or n_pads >= 6:
            role, conf = "ic", 0.90 if pref in ("U", "IC") else 0.75
        elif pref in ("R", "C", "D", "Q", "RN", "RP"):
            role, conf = "passive", 0.85

        # External edge-part & enclosure-locked detection
        is_external_io = bool(_EXTERNAL_EDGE_IO_RE.search(f"{ref_des} {blob}"))
        is_edge_part = (
            (role == "connector" and (is_external_io or _is_near_expert_edge(c_idx, design, tol_mm=3.5)))
            or (role == "rf_module")
            or (role == "led_button" and _is_near_expert_edge(c_idx, design, tol_mm=3.5))
        )
        # Mechanical locking: mounting holes, fiducials, displays, and external/edge connectors
        is_mech_locked = (
            role in ("mechanical", "display")
            or (role == "connector" and (is_external_io or _is_near_expert_edge(c_idx, design, tol_mm=4.0)))
        )

        # Functional domain tagging
        has_analog_net = any(ns.is_analog for ns in attached_nets)
        has_switch_net = any(ns.is_switching for ns in attached_nets)
        has_rf_net = any(ns.is_rf for ns in attached_nets)
        if role == "rf_module" or has_rf_net:
            domain, dom_conf = "rf", 0.92 if role == "rf_module" else 0.80
        elif has_analog_net or _ANALOG_PART_RE.search(blob):
            domain, dom_conf = "analog", 0.88 if has_analog_net else 0.80
        elif role in ("regulator", "inductor", "bulk_cap", "fuse") or has_switch_net or has_hv:
            domain, dom_conf = "power", 0.88 if role in ("regulator", "inductor") else 0.78
        else:
            domain, dom_conf = "digital", 0.75

        antenna_ko = _derive_rf_antenna_keepout(comp) if role == "rf_module" else None
        max_nc_clr = max((ns.clearance_mm for ns in attached_nets), default=0.15)

        comp_sems.append(
            ComponentSemantics(
                comp_idx=c_idx,
                ref_des=ref_des,
                role=role,
                role_confidence=conf,
                domain=domain,
                domain_confidence=dom_conf,
                is_edge_part=is_edge_part,
                is_mechanical_locked=is_mech_locked,
                capacitance_uf=cap_uf,
                has_high_voltage=has_hv,
                has_high_speed=has_hs,
                max_netclass_clearance_mm=max_nc_clr,
                antenna_keepout=antenna_ko,
            )
        )

    # 3. Annotate pins
    pins: dict[tuple[int, int], PinSemantics] = {}
    for c_idx, comp in enumerate(components):
        c_role = comp_sems[c_idx].role
        is_ic_like = c_role in ("ic", "regulator", "rf_module")
        for p_idx, pad in enumerate(comp.get("footprint", {}).get("pads", [])):
            ni = pad_to_net_idx.get((c_idx, p_idx))
            ns = net_sems[ni] if ni is not None else None
            proxy = str(pad.get("electrical_proxy") or "unknown").lower()
            pin_name = str(pad.get("pin_name") or "").upper()

            if c_role == "connector":
                prole, pconf = "connector_pin", 0.92
            elif is_ic_like and (
                (ns is not None and ns.role == "ground")
                or any(k in pin_name for k in ("GND", "VSS", "AGND", "DGND", "PGND"))
            ):
                # Check ground BEFORE power_in: KiCad schematics tag both VDD and GND/VSS as power_in.
                prole = "ic_ground"
                pconf = 0.95 if proxy in ("power_in", "power_out") else 0.90
            elif is_ic_like and (
                (ns is not None and ns.is_power_rail)
                or proxy in ("power_in", "power_out")
                or any(k in pin_name for k in ("VCC", "VDD", "VIN", "VBUS", "AVDD", "DVDD", "VBAT"))
            ):
                prole = "ic_power"
                pconf = 0.95 if proxy in ("power_in", "power_out") else 0.85
            else:
                prole, pconf = "signal", 0.70

            pins[(c_idx, p_idx)] = PinSemantics(
                comp_idx=c_idx,
                pad_idx=p_idx,
                pin_role=prole,
                confidence=pconf,
            )

    # 4. Build parent-child attachment links
    ic_roles = {"ic", "rf_module"}
    reg_roles = {"regulator"}

    # Index IC power pads per power net
    ic_power_pads_by_net: dict[int, list[tuple[int, int]]] = {}
    reg_or_pwr_conn_by_net: dict[int, list[int]] = {}
    for n_idx, net in enumerate(nets):
        if not net_sems[n_idx].is_power_rail:
            continue
        for pr in net.get("pads", []):
            resolved = _resolve_pad_ref(pr)
            if resolved is None:
                continue
            ci, pi = resolved
            cr = comp_sems[ci].role
            if cr in ic_roles or cr == "regulator":
                ic_power_pads_by_net.setdefault(n_idx, []).append((ci, pi))
            if cr in reg_roles or cr == "connector":
                lst = reg_or_pwr_conn_by_net.setdefault(n_idx, [])
                if ci not in lst:
                    lst.append(ci)

    decap_links: list[DecapLink] = []
    bulk_cap_links: list[BulkCapLink] = []
    protection_links: list[ProtectionLink] = []
    crystal_links: list[CrystalLink] = []
    parent_to_children: dict[int, list[int]] = {}

    # Decaps -> IC power pads on same power rail.
    # Distribute decaps across all ICs on the same rail proportional to each
    # IC's power-pin count on that rail (netlist-only, deterministic) so multi-IC
    # boards place each IC's own decaps right after that IC instead of dumping
    # every rail decap onto the single largest IC before other ICs are placed.
    rail_decap_slot: dict[int, int] = {}
    rail_ic_slots: dict[int, list[int]] = {}
    for ni, ic_pads in ic_power_pads_by_net.items():
        # Order ICs by total pad count desc (ties by comp_idx), repeated per power pin on this rail.
        counts_by_ic: dict[int, int] = {}
        for ci, _ in ic_pads:
            counts_by_ic[ci] = counts_by_ic.get(ci, 0) + 1
        ordered_ics = sorted(
            counts_by_ic.keys(),
            key=lambda idx: (-len(components[idx].get("footprint", {}).get("pads", [])), idx),
        )
        # Round-robin across ICs up to each IC's power-pin count on this rail.
        slots: list[int] = []
        max_pins = max(counts_by_ic.values()) if counts_by_ic else 0
        for layer in range(max_pins):
            for ci in ordered_ics:
                if counts_by_ic[ci] > layer:
                    slots.append(ci)
        rail_ic_slots[ni] = slots or ordered_ics

    for cs in comp_sems:
        if cs.role == "decap":
            for ni in comp_to_net_indices[cs.comp_idx]:
                if not net_sems[ni].is_power_rail:
                    continue
                ic_pads = ic_power_pads_by_net.get(ni, [])
                if ic_pads:
                    parent_ics = tuple(sorted({ci for ci, _ in ic_pads}))
                    decap_links.append(
                        DecapLink(
                            cap_idx=cs.comp_idx,
                            power_net_idx=ni,
                            parent_ic_indices=parent_ics,
                            parent_power_pads=tuple(ic_pads),
                        )
                    )
                    slots = rail_ic_slots.get(ni) or list(parent_ics)
                    slot_idx = rail_decap_slot.get(ni, 0)
                    assigned_ic = slots[slot_idx % len(slots)]
                    rail_decap_slot[ni] = slot_idx + 1
                    parent_to_children.setdefault(assigned_ic, []).append(cs.comp_idx)
                    break

        elif cs.role == "bulk_cap":
            for ni in comp_to_net_indices[cs.comp_idx]:
                if not net_sems[ni].is_power_rail:
                    continue
                parents = reg_or_pwr_conn_by_net.get(ni, [])
                if parents:
                    bulk_cap_links.append(
                        BulkCapLink(
                            cap_idx=cs.comp_idx,
                            power_net_idx=ni,
                            parent_indices=tuple(parents),
                        )
                    )
                    # Prefer regulator over connector as primary parent
                    primary = sorted(
                        parents, key=lambda idx: (0 if comp_sems[idx].role == "regulator" else 1, idx)
                    )[0]
                    parent_to_children.setdefault(primary, []).append(cs.comp_idx)
                    break

        elif cs.role in ("esd_tvs", "fuse"):
            # Match to connector sharing a non-ground net.
            # For ESD arrays (which also have a VCC supply bias pin), prefer
            # signal-net connector links over high-fanout global power rails so
            # an Ethernet/USB ESD array isn't spuriously linked to an unrelated
            # 3.3V pin header across the board.
            linked = False
            positions_raw = design.get("placement", {}).get("positions", [])
            cand_nets = [ni for ni in comp_to_net_indices[cs.comp_idx] if net_sems[ni].role != "ground"]
            sig_cands = [ni for ni in cand_nets if not net_sems[ni].is_power_rail]
            pwr_cands = [ni for ni in cand_nets if net_sems[ni].is_power_rail]

            def _pick_connector(conn_pads_list: list[tuple[int, int]]) -> tuple[int, int]:
                if len(conn_pads_list) == 1:
                    return conn_pads_list[0]
                p_self = positions_raw[cs.comp_idx] if cs.comp_idx < len(positions_raw) else None
                if p_self is not None:
                    sx, sy = float(p_self["position"][0]), float(p_self["position"][1])
                    def _dist(item: tuple[int, int]) -> tuple[float, int]:
                        ci_ = item[0]
                        pc = positions_raw[ci_] if ci_ < len(positions_raw) else None
                        if pc is not None:
                            return (math.hypot(float(pc["position"][0]) - sx, float(pc["position"][1]) - sy), ci_)
                        return (float("inf"), ci_)
                    return min(conn_pads_list, key=_dist)
                return min(conn_pads_list, key=lambda item: (0 if comp_sems[item[0]].is_edge_part else 1, item[0]))

            sig_linked_any = False
            for pass_nets in (sig_cands, pwr_cands):
                # If an ESD array already matched signal connector pins, skip
                # board-wide power rails (e.g. its P3V3 VCC bias pin).
                if pass_nets is pwr_cands and cs.role == "esd_tvs" and sig_linked_any:
                    break
                for ni in pass_nets:
                    net_pads = [
                        r for r in (_resolve_pad_ref(pr) for pr in nets[ni].get("pads", []))
                        if r is not None
                    ]
                    # Skip high-fanout board-wide rails (> 10 pads) for ESD arrays.
                    if cs.role == "esd_tvs" and len(net_pads) > 10:
                        continue
                    conn_pads = [
                        (ci, pi) for ci, pi in net_pads if comp_sems[ci].role == "connector"
                    ]
                    if not conn_pads:
                        continue
                    downstream_ics = tuple(
                        sorted(
                            {
                                ci
                                for ci, _ in net_pads
                                if comp_sems[ci].role in ("ic", "regulator", "rf_module")
                            }
                        )
                    )
                    conn_idx, conn_pad_idx = _pick_connector(conn_pads)
                    protection_links.append(
                        ProtectionLink(
                            prot_idx=cs.comp_idx,
                            connector_idx=conn_idx,
                            net_idx=ni,
                            connector_pad_idx=conn_pad_idx,
                            downstream_ic_indices=downstream_ics,
                        )
                    )
                    if not net_sems[ni].is_power_rail:
                        sig_linked_any = True
                    if not linked:
                        parent_to_children.setdefault(conn_idx, []).append(cs.comp_idx)
                        linked = True

        elif cs.role == "crystal":
            ic_pad_hits: dict[int, list[int]] = {}
            for ni in comp_to_net_indices[cs.comp_idx]:
                if net_sems[ni].role in ("ground", "power"):
                    continue
                for pr in nets[ni].get("pads", []):
                    resolved = _resolve_pad_ref(pr)
                    if resolved is None:
                        continue
                    ci, pi = resolved
                    if comp_sems[ci].role in ("ic", "rf_module"):
                        ic_pad_hits.setdefault(ci, []).append(pi)
            if ic_pad_hits:
                parent_ic = max(ic_pad_hits, key=lambda idx: len(ic_pad_hits[idx]))
                crystal_links.append(
                    CrystalLink(
                        crystal_idx=cs.comp_idx,
                        parent_ic_idx=parent_ic,
                        ic_pad_indices=tuple(sorted(set(ic_pad_hits[parent_ic]))),
                    )
                )
                parent_to_children.setdefault(parent_ic, []).append(cs.comp_idx)

    # 5. Diff-pair matched passive/protection partners (schedule consecutively)
    diff_pair_links: list[tuple[int, int]] = []
    net_by_name = {n.get("name", ""): n for n in nets if n.get("name")}
    seen_dp_nets: set[tuple[str, str]] = set()
    seen_dp_comps: set[tuple[int, int]] = set()
    for net in nets:
        nm = net.get("name", "")
        partner = net.get("diff_pair_id")
        if not partner or partner not in net_by_name:
            continue
        key = tuple(sorted((nm, partner)))
        if key in seen_dp_nets:
            continue
        seen_dp_nets.add(key)
        comps_a = {
            r[0]
            for r in (_resolve_pad_ref(pr) for pr in net.get("pads", []))
            if r is not None
            and comp_sems[r[0]].role in ("passive", "esd_tvs", "fuse", "inductor")
        }
        comps_b = {
            r[0]
            for r in (_resolve_pad_ref(pr) for pr in net_by_name[partner].get("pads", []))
            if r is not None
            and comp_sems[r[0]].role in ("passive", "esd_tvs", "fuse", "inductor")
        }
        only_a = sorted(comps_a - comps_b)
        only_b = sorted(comps_b - comps_a)
        for ca, cb in zip(only_a, only_b):
            if comp_sems[ca].role == comp_sems[cb].role:
                pair = (min(ca, cb), max(ca, cb))
                if pair not in seen_dp_comps:
                    seen_dp_comps.add(pair)
                    diff_pair_links.append(pair)
                    parent_to_children.setdefault(pair[0], []).append(pair[1])

    # Deduplicate children lists deterministically
    for pid in list(parent_to_children):
        seen: set[int] = set()
        deduped: list[int] = []
        for cid in parent_to_children[pid]:
            if cid != pid and cid not in seen:
                seen.add(cid)
                deduped.append(cid)
        parent_to_children[pid] = deduped

    return DesignSemantics(
        components=comp_sems,
        nets=net_sems,
        pins=pins,
        decap_links=decap_links,
        bulk_cap_links=bulk_cap_links,
        protection_links=protection_links,
        crystal_links=crystal_links,
        diff_pair_links=diff_pair_links,
        parent_to_children=parent_to_children,
    )


def parent_first_placement_order(
    base_order: list[int],
    semantics: DesignSemantics,
    locked_indices: set[int] | None = None,
    priority_macros: set[int] | None = None,
) -> list[int]:
    """Reorder ``base_order`` so children follow immediately after their parent.

    - Any ``locked_indices`` are excluded from the returned active order (they are
      pre-placed at ``reset()``).
    - Any huge unlocked ``priority_macros`` (e.g. daughterboard sockets spanning
      >15% of board area) are placed FIRST so small passives cannot fragment the
      board and deadlock them; their children follow immediately after them.
    - Next, children attached to already-locked enclosure parts (e.g. ESD/TVS/fuses
      for locked connectors) are scheduled while perimeter space beside the
      connectors is free.
    - Finally, remaining parts follow area-descending base order, pulling each
      IC/regulator's decaps, crystals, and bulk caps immediately after their parent.
    """
    locked = locked_indices or set()
    macros = priority_macros or set()
    allowed = [i for i in base_order if i not in locked]
    allowed_set = set(allowed)
    pos_in_base = {idx: rank for rank, idx in enumerate(allowed)}

    # Role priority for children attached to the same parent:
    # protection -> crystal -> decap -> bulk_cap -> others
    child_prio = {
        "esd_tvs": 0,
        "fuse": 1,
        "crystal": 2,
        "decap": 3,
        "bulk_cap": 4,
    }

    def _sorted_children(parent_idx: int) -> list[int]:
        raw = [c for c in semantics.parent_to_children.get(parent_idx, []) if c in allowed_set]
        raw.sort(
            key=lambda c: (
                child_prio.get(semantics.components[c].role, 9),
                pos_in_base.get(c, 10**9),
            )
        )
        return raw

    ordered: list[int] = []
    emitted: set[int] = set()

    # 0) Giant unlocked macro modules (>15% board area) first to prevent bin-packing deadlocks
    for idx in allowed:
        if idx in macros and idx not in emitted:
            emitted.add(idx)
            ordered.append(idx)
            for child in _sorted_children(idx):
                if child not in emitted:
                    emitted.add(child)
                    ordered.append(child)

    # 1) Children of already-locked enclosure parts (e.g. ESD/TVS/fuses next to locked connectors)
    for l_idx in sorted(locked):
        for child in _sorted_children(l_idx):
            if child not in emitted:
                emitted.add(child)
                ordered.append(child)

    # 2) Remaining parts in area-descending base order, pulling children immediately after parent
    for idx in allowed:
        if idx in emitted:
            continue
        emitted.add(idx)
        ordered.append(idx)
        for child in _sorted_children(idx):
            if child not in emitted:
                emitted.add(child)
                ordered.append(child)

    return ordered
