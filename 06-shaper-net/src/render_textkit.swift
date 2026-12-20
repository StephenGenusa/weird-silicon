// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Render text in an AppKit NSTextView (the text system TextEdit is built on) with the
// font registered for this process only (nothing is installed system-wide), save a PNG.
//
//   render_textkit <font.otf> <texts.txt> <out.png> [font size] [width]

import AppKit
import CoreText

let args = CommandLine.arguments
if args.count < 4 {
    FileHandle.standardError.write("usage: render_textkit <font> <texts.txt> <out.png> [size] [width]\n".data(using: .utf8)!)
    exit(2)
}
let fontURL = URL(fileURLWithPath: args[1])
let text = (try! String(contentsOfFile: args[2], encoding: .utf8)).trimmingCharacters(in: .newlines)
let outURL = URL(fileURLWithPath: args[3])
let size = args.count > 4 ? CGFloat(Double(args[4])!) : 22
let width = args.count > 5 ? CGFloat(Double(args[5])!) : 1500

var err: Unmanaged<CFError>?
if !CTFontManagerRegisterFontsForURL(fontURL as CFURL, .process, &err) {
    FileHandle.standardError.write("font registration failed: \(String(describing: err))\n".data(using: .utf8)!)
    exit(1)
}
let descs = CTFontManagerCreateFontDescriptorsFromURL(fontURL as CFURL) as! [CTFontDescriptor]
let psName = CTFontDescriptorCopyAttribute(descs[0], kCTFontNameAttribute) as! String
guard let font = NSFont(name: psName, size: size) else {
    FileHandle.standardError.write("NSFont could not find \(psName)\n".data(using: .utf8)!)
    exit(1)
}

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let lines = text.components(separatedBy: "\n").count
let height = CGFloat(lines) * size * 1.9 + 40
let view = NSTextView(frame: NSRect(x: 0, y: 0, width: width, height: height))
view.isRichText = false
view.drawsBackground = true
view.backgroundColor = .white
view.textColor = NSColor(calibratedRed: 0.07, green: 0.08, blue: 0.10, alpha: 1)
view.font = font
view.textContainerInset = NSSize(width: 16, height: 16)
view.textContainer?.widthTracksTextView = false
view.textContainer?.containerSize = NSSize(width: 1_000_000, height: 1_000_000)   // no soft wrapping
view.string = text
if let tlm = view.textLayoutManager {
    tlm.ensureLayout(for: tlm.documentRange)                 // TextKit 2 (what TextEdit uses today)
} else {
    view.layoutManager?.ensureLayout(for: view.textContainer!)
}

guard let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { exit(1) }
view.cacheDisplay(in: view.bounds, to: rep)
try! rep.representation(using: .png, properties: [:])!.write(to: outURL)
let usesTextKit2 = view.textLayoutManager != nil
print("{\"engine\":\"AppKit NSTextView\",\"textkit2\":\(usesTextKit2),\"font\":\"\(psName)\",\"lines\":\(lines),\"png\":\"\(outURL.path)\"}")
