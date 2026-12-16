# SPDX-License-Identifier: MIT
"""Authoring and damage only. Never imported by inference."""
from pathlib import Path
from wheel.wheelfile import WheelFile
from zipfile import ZipFile,ZIP_STORED
import zlib, hashlib, json, re, sys, subprocess,struct
root=Path(sys.argv[1])
files={}
files['pulsekit.py']='''"""Telemetry for a pulse recorder."""

def pulse_count(pulse_times):
    return ~len(pulse_times)~


def peak_level(peak_levels):
    return ~max(peak_levels)~


def total_gap(gap_lengths):
    return ~sum(gap_lengths)~


def ordered_volts(voltages):
    return ~sorted(voltages)~
'''
files['tilebudget.py']='''def tile_budget(width, height, tile_size):
    """Count full tiles and the unused pixel area."""
    if tile_size <= 0:
        raise ValueError("invalid tile size")
    columns = ~width // tile_size~
    rows = ~height // tile_size~
    count = ~columns * rows~
    used = count * tile_size * tile_size
    remaining = ~width * height~ - used
    return count, remaining
'''
files['tickspan.py']='''def tick_stats(ticks):
    """First tick, last tick, span and mean step."""
    if not ticks:
        return None
    first = ~min(ticks)~
    last = ~max(ticks)~
    span = ~last - first~
    steps = ~len(ticks)~ - 1
    return first, last, span, span / steps if steps else 0.0
'''
files['shuttle.py']='''def shuttle_manifest(lines):
    """Collect distinct station codes, ignoring blank and comment lines."""
    stations = set()
    for line in lines:
        code = ~line.strip()~
        if not code or code.~startswith~("#"):
            continue
        stations.~add(code)~
    return ~sorted(stations)~
'''
files['fanwindow.py']='''def window_mean(samples, window_size):
    """Return the mean of the last complete window."""
    if window_size <= 0:
        raise ValueError("nonpositive window")
    if ~len(samples)~ < window_size:
        return None
    recent = samples[~-window_size~:]
    total = ~sum(recent)~
    return ~total / window_size~
'''
files['parcel.py']='''def parcel_totals(parcels):
    """Accumulate parcel weight and count by route."""
    totals = {}
    for route, weight in parcels:
        if route ~not in totals~:
            totals[route] = [0, 0]
        ~totals[route]~[0] += weight
        ~totals[route]~[1] += 1
    return ~totals.items()~
'''
files['waveclip.py']='''def clip_wave(samples, lower, upper):
    """Clamp the waveform in place and count clipped samples."""
    changed = 0
    for index, value in ~enumerate(samples)~:
        if ~value < lower~:
            samples[index] = lower
            changed += 1
        elif ~value > upper~:
            samples[index] = upper
            ~changed += 1~
    return changed
'''
files['lattice.py']='''def trace_lattice(points):
    """Yield adjacent coordinate differences, skipping duplicates."""
    previous = None
    for point in points:
        if previous ~is not None~ and point != previous:
            dx = ~point[0] - previous[0]~
            dy = ~point[1] - previous[1]~
            yield dx, dy
        ~previous = point~
'''
files['basin.c']='''double basin_area(double length, double width) {
    return ~length * width~;
}

double basin_volume(double area, double depth) {
    return ~area * depth~;
}

double fill_time(double volume, double flow) {
    return ~volume / flow~;
}

double remaining_volume(double capacity, double used) {
    return ~capacity - used~;
}
'''
files['panels.c']='''#include <stddef.h>
double panel_average(const double *levels, size_t count) {
    if (~count == 0~) return 0.0;
    double total = 0.0;
    for (size_t i = 0; ~i < count~; i++) {
        total += ~levels[i]~;
    }
    return ~total / count~;
}
'''
files['thermostat.c']='''int limit_temperature(int value, int minimum, int maximum) {
    if (value < minimum) ~return minimum~;
    if (value > maximum) ~return maximum~;
    return value;
}

int heater_enabled(int current, int target) {
    return ~current < target~;
}

int cooler_enabled(int current, int target) {
    return ~current > target~;
}
'''
files['scanline.c']='''#include <stddef.h>
void flip_row(unsigned char *pixels, size_t width) {
    for (size_t left = 0; left < ~width / 2~; ++left) {
        size_t right = ~width - left - 1~;
        unsigned char tmp = ~pixels[left]~;
        pixels[left] = ~pixels[right]~;
        pixels[right] = tmp;
    }
}
'''
files['routefee.py']='''def rail_fee(stops, night, baggage):
    """Compute the fee in cents under the depot tariff."""
    base = ~173 + 29 * stops~
    extra = ~41 if night else 0~
    cargo = max(0, ~baggage - 7~) * 12
    return min(~base + extra + cargo~, 2900)
'''
files['mosaic.py']='''def mosaic_key(row, column, layer):
    """Create a short, deterministic display key for a cached tile."""
    index = ~(row * 37 + column)~ % 509
    prefix = ~"vlt" if layer~ else "srf"
    band = ~(layer + row)~ % 13
    return f"~{prefix}-{band:02x}~-{index:03x}"
'''
cases=[]
for name,s in files.items():
    source=b''
    holes=[]
    for i,piece in enumerate(s.split('~')):
        if i%2:
            assert 8<=len(piece)<=24 and piece.strip()
            holes.append((len(source),len(piece)))
        source+=piece.encode('ascii')
    assert len(holes)==4
    frozen=bytearray(source)
    for o,l in holes: frozen[o:o+l]=bytes(l)
    for part in ['gold','blind']: (root/part).mkdir(exist_ok=True)
    (root/'gold'/name).write_bytes(source)
    if name.endswith('.c'):
        subprocess.run(['gcc','-Wall','-Werror','-fsyntax-only',root/'gold'/name],check=True)
    else: compile(source,name,'exec')
    case=dict(name=name,holes=holes)
    if name=='pulsekit.py':
        whl='pulsekit-0.1.0-py3-none-any.whl'
        info='pulsekit-0.1.0.dist-info/'
        with WheelFile(str(root/'gold'/whl),'w',compression=ZIP_STORED) as z:
            z.writestr(name,source)
            z.writestr(info+'METADATA','Metadata-Version: 2.1\nName: pulsekit\nVersion: 0.1.0\nLicense: MIT\n\n')
            z.writestr(info+'WHEEL','Wheel-Version: 1.0\nGenerator: wheel\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
        raw=bytearray((root/'gold'/whl).read_bytes())
        with ZipFile(root/'gold'/whl) as z:
            f=z.getinfo(name)
            assert f.compress_type==0 and z.testzip() is None
            start=f.header_offset+30+sum(struct.unpack_from('<HH',raw,f.header_offset+26))
            assert raw[start:start+len(source)]==source
        raw[start:start+len(source)]=frozen
        (root/'blind'/whl).write_bytes(raw)
        case.update(input=whl,member=name)
    else:
        (root/'blind'/name).write_bytes(frozen)
        case.update(input=name,crc='%08x'%zlib.crc32(source),sha=hashlib.sha256(source).hexdigest())
    cases.append(case)
(root/'blind/manifest.json').write_text(json.dumps(cases,indent=2))
print(len(cases), [sum(l for o,l in c['holes']) for c in cases])
