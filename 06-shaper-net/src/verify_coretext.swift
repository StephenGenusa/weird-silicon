// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Shape text with Apple CoreText using a font file (not installed system-wide) and
// dump the glyph names / glyph IDs returned by CTLineGetGlyphRuns as JSON lines.
// Optionally render lines to PNG with CoreGraphics.
//
//   verify_coretext <font.otf> <texts.txt> <out.jsonl> [--png <dir> --png-lines 0,5,9] [--size 48]
//                   [--repeat N] [--wrap <width pt>]
//
// With --wrap the text is laid out by CTFramesetter into a column of the given width
// (soft line breaks, the way TextEdit lays out a paragraph) and the glyphs of all lines
// are concatenated, which shows whether the hidden state survives line wrapping.

import AppKit
import CoreText
import Foundation

func fail(_ msg: String) -> Never {
    FileHandle.standardError.write((msg + "\n").data(using: .utf8)!)
    exit(2)
}

let args = CommandLine.arguments
if args.count < 4 { fail("usage: verify_coretext <font> <texts.txt> <out.jsonl> [--png dir --png-lines i,j] [--size pt] [--repeat n]") }
let fontURL = URL(fileURLWithPath: args[1])
let textPath = args[2]
let outPath = args[3]
var pngDir: String? = nil
var pngLines: [Int] = []
var size: CGFloat = 48
var repeatN = 1
var wrapWidth: CGFloat = 0
var i = 4
while i < args.count {
    switch args[i] {
    case "--png": pngDir = args[i + 1]; i += 2
    case "--png-lines": pngLines = args[i + 1].split(separator: ",").compactMap { Int($0) }; i += 2
    case "--size": size = CGFloat(Double(args[i + 1])!); i += 2
    case "--repeat": repeatN = Int(args[i + 1])!; i += 2
    case "--wrap": wrapWidth = CGFloat(Double(args[i + 1])!); i += 2
    default: fail("unknown argument \(args[i])")
    }
}

guard let descs = CTFontManagerCreateFontDescriptorsFromURL(fontURL as CFURL) as? [CTFontDescriptor],
      let desc = descs.first else { fail("CoreText could not open font \(args[1])") }
let font = CTFontCreateWithFontDescriptor(desc, size, nil)
let fontPS = CTFontCopyPostScriptName(font) as String

guard let raw = try? String(contentsOfFile: textPath, encoding: .utf8) else { fail("cannot read \(textPath)") }
var lines = raw.components(separatedBy: "\n")
if lines.last == "" { lines.removeLast() }

func makeLine(_ s: String) -> CTLine {
    let attr = NSAttributedString(string: s, attributes: [
        NSAttributedString.Key(kCTFontAttributeName as String): font,
        NSAttributedString.Key(kCTForegroundColorFromContextAttributeName as String): true,
    ])
    return CTLineCreateWithAttributedString(attr)
}

struct Shaped {
    var names: [String] = []
    var ids: [Int] = []
    var fonts: [String] = []
    var width: Double = 0
    var lines: Int = 1
}

func wrappedLines(_ s: String) -> [CTLine] {
    let attr = NSAttributedString(string: s, attributes: [
        NSAttributedString.Key(kCTFontAttributeName as String): font,
    ])
    let setter = CTFramesetterCreateWithAttributedString(attr)
    let path = CGPath(rect: CGRect(x: 0, y: 0, width: wrapWidth, height: 1_000_000), transform: nil)
    let frame = CTFramesetterCreateFrame(setter, CFRangeMake(0, 0), path, nil)
    return CTFrameGetLines(frame) as! [CTLine]
}

func shape(_ s: String) -> Shaped {
    var out = Shaped()
    var runs: [CTRun] = []
    if wrapWidth > 0 {
        let ls = wrappedLines(s)
        out.lines = ls.count
        for l in ls { runs += CTLineGetGlyphRuns(l) as! [CTRun] }
    } else {
        let line = makeLine(s)
        out.width = CTLineGetTypographicBounds(line, nil, nil, nil)
        runs = CTLineGetGlyphRuns(line) as! [CTRun]
    }
    for run in runs {
        let n = CTRunGetGlyphCount(run)
        var glyphs = [CGGlyph](repeating: 0, count: n)
        CTRunGetGlyphs(run, CFRangeMake(0, n), &glyphs)
        let attrs = CTRunGetAttributes(run) as NSDictionary
        let runFont = attrs[kCTFontAttributeName as String] as! CTFont
        let ps = CTFontCopyPostScriptName(runFont) as String
        out.fonts.append(ps)
        for g in glyphs {
            out.ids.append(Int(g))
            out.names.append((CTFontCopyNameForGlyph(runFont, g) as String?) ?? "gid\(g)")
        }
    }
    return out
}

// timing pass (shaping only), then the recorded pass
var total = 0
let t0 = DispatchTime.now().uptimeNanoseconds
for _ in 0..<repeatN {
    for s in lines {
        let line = makeLine(s)
        total += CTLineGetGlyphCount(line)
    }
}
let t1 = DispatchTime.now().uptimeNanoseconds
let ms = Double(t1 - t0) / 1e6

var outText = ""
for s in lines {
    let r = shape(s)
    let obj: [String: Any] = ["glyphs": r.names, "ids": r.ids, "fonts": r.fonts, "width": r.width, "lines": r.lines]
    let data = try! JSONSerialization.data(withJSONObject: obj, options: [])
    outText += String(data: data, encoding: .utf8)! + "\n"
}
try! outText.write(toFile: outPath, atomically: true, encoding: .utf8)

if let dir = pngDir {
    try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
    let pad: CGFloat = 24
    for idx in pngLines where idx < lines.count {
        let line = makeLine(lines[idx])
        var ascent: CGFloat = 0, descent: CGFloat = 0, leading: CGFloat = 0
        let w = CGFloat(CTLineGetTypographicBounds(line, &ascent, &descent, &leading))
        let width = Int(ceil(w + 2 * pad)), height = Int(ceil(ascent + descent + 2 * pad))
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { continue }
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        ctx.setFillColor(CGColor(red: 0.07, green: 0.08, blue: 0.10, alpha: 1))
        ctx.textPosition = CGPoint(x: pad, y: pad + descent)
        CTLineDraw(line, ctx)
        if let img = ctx.makeImage() {
            let rep = NSBitmapImageRep(cgImage: img)
            let data = rep.representation(using: .png, properties: [:])!
            try! data.write(to: URL(fileURLWithPath: "\(dir)/coretext_\(String(format: "%04d", idx)).png"))
        }
    }
}

let summary: [String: Any] = [
    "engine": "CoreText", "font_postscript_name": fontPS, "lines": lines.count, "repeat": repeatN,
    "total_glyphs_timed": total, "shape_ms_total": ms,
    "ms_per_input": ms / Double(max(1, lines.count * repeatN)),
    "inputs_per_s": Double(lines.count * repeatN) / (ms / 1000.0),
    "os": ProcessInfo.processInfo.operatingSystemVersionString,
]
let sdata = try! JSONSerialization.data(withJSONObject: summary, options: [.sortedKeys])
print(String(data: sdata, encoding: .utf8)!)
