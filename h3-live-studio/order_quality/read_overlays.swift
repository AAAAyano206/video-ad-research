// A read-only independent macOS Vision OCR audit, run on decoded MP4 frames.
import Foundation
import Vision
import ImageIO

struct Observation: Encodable {
    let text: String
    let confidence: Float
    let box: [Int]
}

func inspect(_ path: String) throws -> [Observation] {
    let url = URL(fileURLWithPath: path)
    guard let imageSource = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(imageSource, 0, nil) else {
        throw NSError(domain: "Unreadable frame", code: 1)
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    request.usesLanguageCorrection = false
    request.minimumTextHeight = 0.008
    try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
    return (request.results ?? []).compactMap { region in
        guard let candidate = region.topCandidates(1).first else { return nil }
        let rect = region.boundingBox
        let w = Double(image.width), h = Double(image.height)
        let bounds = [rect.minX*w, (1-rect.maxY)*h, rect.maxX*w, (1-rect.minY)*h]
        return Observation(text: candidate.string, confidence: candidate.confidence, box: bounds.map { Int($0.rounded()) })
    }
}

var results: [String: [Observation]] = [:]
for path in CommandLine.arguments.dropFirst() {
    results[URL(fileURLWithPath: path).lastPathComponent] = try inspect(path)
}
let encoder = JSONEncoder()
encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
FileHandle.standardOutput.write(try encoder.encode(results))
