// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Render a local HTML page in WebKit (the Safari engine, text shaped by CoreText) with
// JavaScript switched off and save a PNG snapshot.
//
//   snapshot_webkit <page.html> <out.png> [width] [height]

import AppKit
import WebKit

let args = CommandLine.arguments
if args.count < 3 {
    FileHandle.standardError.write("usage: snapshot_webkit <page.html> <out.png> [width] [height]\n".data(using: .utf8)!)
    exit(2)
}
let pageURL = URL(fileURLWithPath: args[1])
let outURL = URL(fileURLWithPath: args[2])
let width = args.count > 3 ? Double(args[3])! : 1280
let height = args.count > 4 ? Double(args[4])! : 900

final class Delegate: NSObject, WKNavigationDelegate {
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        // give the web font a moment to load and the layout to settle
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) {
            let cfg = WKSnapshotConfiguration()
            cfg.rect = CGRect(x: 0, y: 0, width: width, height: height)
            webView.takeSnapshot(with: cfg) { image, error in
                guard let image = image, let tiff = image.tiffRepresentation,
                      let rep = NSBitmapImageRep(data: tiff),
                      let png = rep.representation(using: .png, properties: [:]) else {
                    FileHandle.standardError.write("snapshot failed: \(String(describing: error))\n".data(using: .utf8)!)
                    exit(1)
                }
                try! png.write(to: outURL)
                print("{\"engine\":\"WebKit\",\"javascript_enabled\":false,\"png\":\"\(outURL.path)\",\"pixels\":[\(rep.pixelsWide),\(rep.pixelsHigh)]}")
                exit(0)
            }
        }
    }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        FileHandle.standardError.write("navigation failed: \(error)\n".data(using: .utf8)!)
        exit(1)
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let config = WKWebViewConfiguration()
config.defaultWebpagePreferences.allowsContentJavaScript = false
let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: width, height: height), configuration: config)
let delegate = Delegate()
webView.navigationDelegate = delegate
webView.loadFileURL(pageURL, allowingReadAccessTo: pageURL.deletingLastPathComponent())
DispatchQueue.main.asyncAfter(deadline: .now() + 30) {
    FileHandle.standardError.write("timeout\n".data(using: .utf8)!)
    exit(1)
}
app.run()
