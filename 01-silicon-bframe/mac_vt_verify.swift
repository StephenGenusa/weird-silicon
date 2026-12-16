/*
 * SILICON-BFRAME Native Apple Silicon VideoToolbox Hardware Verifier (MIT License)
 * Decodes a standard H.264 Annex B neural network bitstream strictly via Apple's
 * hardware Media Engine (RequireHardwareAcceleratedVideoDecoder = true) and dumps
 * raw Y planes (or final frame) for bit-exact verification.
 */
import Foundation
import CoreMedia
import CoreVideo
import VideoToolbox

guard CommandLine.arguments.count >= 3 else {
    fputs("Usage: mac_vt_verify <input.h264> <output_y.raw> [--repeats N]\n", stderr)
    exit(1)
}
let inPath = CommandLine.arguments[1]
let outPath = CommandLine.arguments[2]
var repeats = 1
if CommandLine.arguments.count >= 5 && CommandLine.arguments[3] == "--repeats" {
    repeats = max(1, Int(CommandLine.arguments[4]) ?? 1)
}

let data = try Data(contentsOf: URL(fileURLWithPath: inPath))
let bytes = [UInt8](data)

var nalStarts: [Int] = []
var idx = 0
while idx + 3 < bytes.count {
    if bytes[idx] == 0 && bytes[idx+1] == 0 && bytes[idx+2] == 0 && bytes[idx+3] == 1 {
        nalStarts.append(idx + 4)
        idx += 4
    } else {
        idx += 1
    }
}

var sps: [UInt8]? = nil
var pps: [UInt8]? = nil
var vclNals: [[UInt8]] = []
for i in 0..<nalStarts.count {
    let s = nalStarts[i]
    let e = (i + 1 < nalStarts.count) ? (nalStarts[i + 1] - 4) : bytes.count
    let nal = Array(bytes[s..<e])
    guard !nal.isEmpty else { continue }
    let t = nal[0] & 0x1F
    if t == 7 { sps = nal }
    else if t == 8 { pps = nal }
    else if t == 1 || t == 5 { vclNals.append(nal) }
}
guard let spsBytes = sps, let ppsBytes = pps else {
    fputs("ERROR: Missing SPS or PPS\n", stderr)
    exit(1)
}

var formatDesc: CMFormatDescription?
spsBytes.withUnsafeBufferPointer { spsBuf in
    ppsBytes.withUnsafeBufferPointer { ppsBuf in
        let ptrs = [spsBuf.baseAddress!, ppsBuf.baseAddress!]
        let sizes = [spsBytes.count, ppsBytes.count]
        let st = CMVideoFormatDescriptionCreateFromH264ParameterSets(
            allocator: kCFAllocatorDefault,
            parameterSetCount: 2,
            parameterSetPointers: ptrs,
            parameterSetSizes: sizes,
            nalUnitHeaderLength: 4,
            formatDescriptionOut: &formatDesc
        )
        precondition(st == noErr, "CMVideoFormatDescriptionCreate failed: \(st)")
    }
}

let decoderSpec: [CFString: Any] = [
    kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder: true
]
let destAttrs: [CFString: Any] = [
    kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
]

var session: VTDecompressionSession?
let stCreate = VTDecompressionSessionCreate(
    allocator: kCFAllocatorDefault,
    formatDescription: formatDesc!,
    decoderSpecification: decoderSpec as CFDictionary,
    imageBufferAttributes: destAttrs as CFDictionary,
    outputCallback: nil,
    decompressionSessionOut: &session
)
guard stCreate == noErr, let vtSession = session else {
    fputs("ERROR: Hardware VTDecompressionSessionCreate failed: \(stCreate)\n", stderr)
    exit(1)
}

let hwUsedPtr = UnsafeMutablePointer<CFTypeRef?>.allocate(capacity: 1)
hwUsedPtr.initialize(to: nil)
VTSessionCopyProperty(vtSession, key: kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder, allocator: kCFAllocatorDefault, valueOut: hwUsedPtr)
let hwFlag = (hwUsedPtr.pointee as? Bool) ?? ((hwUsedPtr.pointee as? NSNumber)?.boolValue ?? false)
hwUsedPtr.deallocate()

// Pre-build AVCC sample buffers for each NAL
var sampleBuffers: [CMSampleBuffer] = []
for (fidx, nal) in vclNals.enumerated() {
    var avcc = Data(capacity: 4 + nal.count)
    var lenBE = UInt32(nal.count).bigEndian
    withUnsafeBytes(of: &lenBE) { avcc.append(contentsOf: $0) }
    avcc.append(contentsOf: nal)

    var blockBuf: CMBlockBuffer?
    avcc.withUnsafeBytes { rawBuf in
        let s1 = CMBlockBufferCreateWithMemoryBlock(
            allocator: kCFAllocatorDefault, memoryBlock: nil, blockLength: avcc.count,
            blockAllocator: kCFAllocatorDefault, customBlockSource: nil,
            offsetToData: 0, dataLength: avcc.count, flags: 0, blockBufferOut: &blockBuf
        )
        precondition(s1 == noErr)
        let s2 = CMBlockBufferReplaceDataBytes(
            with: rawBuf.baseAddress!, blockBuffer: blockBuf!, offsetIntoDestination: 0, dataLength: avcc.count
        )
        precondition(s2 == noErr)
    }
    var timing = CMSampleTimingInfo(
        duration: CMTime(value: 1, timescale: 60),
        presentationTimeStamp: CMTime(value: CMTimeValue(fidx), timescale: 60),
        decodeTimeStamp: CMTime(value: CMTimeValue(fidx), timescale: 60)
    )
    var sz = avcc.count
    var sb: CMSampleBuffer?
    let s3 = CMSampleBufferCreateReady(
        allocator: kCFAllocatorDefault, dataBuffer: blockBuf, formatDescription: formatDesc,
        sampleCount: 1, sampleTimingEntryCount: 1, sampleTimingArray: &timing,
        sampleSizeEntryCount: 1, sampleSizeArray: &sz, sampleBufferOut: &sb
    )
    precondition(s3 == noErr)
    sampleBuffers.append(sb!)
}

final class Collector {
    var yData = Data()
    var frames = 0
}
let collector = Collector()

func decodePass(saveOutput: Bool) {
    for sb in sampleBuffers {
        var flagsOut: VTDecodeInfoFlags = []
        let st = VTDecompressionSessionDecodeFrame(vtSession, sampleBuffer: sb, flags: [], infoFlagsOut: &flagsOut) { status, _, imageBuffer, _, _ in
            guard status == noErr, let pb = imageBuffer else {
                fputs("ERROR: VT decode callback status=\(status)\n", stderr)
                exit(1)
            }
            if saveOutput {
                CVPixelBufferLockBaseAddress(pb, .readOnly)
                defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
                let w = CVPixelBufferGetWidthOfPlane(pb, 0)
                let h = CVPixelBufferGetHeightOfPlane(pb, 0)
                let bpr = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
                let base = CVPixelBufferGetBaseAddressOfPlane(pb, 0)!.assumingMemoryBound(to: UInt8.self)
                for row in 0..<h {
                    collector.yData.append(base.advanced(by: row * bpr), count: w)
                }
            }
            collector.frames += 1
        }
        if st != noErr {
            fputs("ERROR: VTDecompressionSessionDecodeFrame failed: \(st)\n", stderr)
            exit(1)
        }
    }
    VTDecompressionSessionWaitForAsynchronousFrames(vtSession)
}

// Pass 0: capture exact pixel dump
decodePass(saveOutput: true)
try collector.yData.write(to: URL(fileURLWithPath: outPath))

// Benchmark passes (zero host copy of intermediate frames)
collector.frames = 0
let t0 = CFAbsoluteTimeGetCurrent()
for _ in 0..<repeats {
    decodePass(saveOutput: false)
}
let elapsed = CFAbsoluteTimeGetCurrent() - t0
let bfps = Double(collector.frames) / elapsed
let infFps = Double(repeats) / elapsed
print(String(format: "VIDEOTOOLBOX_NATIVE: hw_accel=%@ frames_per_inf=%d repeats=%d elapsed=%.4fs bframe_fps=%.1f inf_fps=%.2f ms_per_inf=%.3f",
             hwFlag ? "true" : "false", vclNals.count, repeats, elapsed, bfps, infFps, 1000.0 / infFps))
