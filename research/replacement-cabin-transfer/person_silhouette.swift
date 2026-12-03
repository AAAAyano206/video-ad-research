import CoreGraphics
import CoreVideo
import Foundation
import Vision

// Input: contiguous 576×384 RGB frames. Output: one 512×384 local mask per frame.
let width = 576
let height = 384
let frameBytes = width * height * 3
let source = FileHandle.standardInput.readDataToEndOfFile()
guard !source.isEmpty, source.count.isMultiple(of: frameBytes) else {
    fatalError("Expected whole RGB frames on standard input")
}
let detector = VNGeneratePersonSegmentationRequest()
detector.qualityLevel = .balanced
detector.outputPixelFormat = kCVPixelFormatType_OneComponent8
detector.usesCPUOnly = true
let handler = VNSequenceRequestHandler()
let colorSpace = CGColorSpaceCreateDeviceRGB()

for offset in stride(from: 0, to: source.count, by: frameBytes) {
    let frame = source.subdata(in: offset ..< offset + frameBytes)
    let provider = CGDataProvider(data: frame as CFData)!
    let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24,
                        bytesPerRow: width * 3, space: colorSpace,
                        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue), provider: provider,
                        decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
    try handler.perform([detector], on: image, orientation: .up)
    guard let buffer = detector.results?.first?.pixelBuffer,
          CVPixelBufferGetWidth(buffer) == 512, CVPixelBufferGetHeight(buffer) == 384 else {
        fatalError("Expected a 512×384 balanced person mask")
    }
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    guard let data = CVPixelBufferGetBaseAddress(buffer)?.assumingMemoryBound(to: UInt8.self) else {
        fatalError("The foreground mask was not readable")
    }
    let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
    var mask = Data(capacity: 512 * 384)
    for row in 0 ..< 384 {
        mask.append(data + row * bytesPerRow, count: 512)
    }
    CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
    FileHandle.standardOutput.write(mask)
}
