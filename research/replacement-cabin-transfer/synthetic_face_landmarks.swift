import CoreGraphics
import Foundation
import Vision

struct Face: Encodable {
    let confidence: Float
    let bounds: [CGFloat]
    let yaw: Double?
    let roll: Double?
    let eyes: [[CGFloat]]
    let jaw: [[CGFloat]]
    let nose: [[CGFloat]]
    let lips: [[CGFloat]]
}

struct Picture: Encodable {
    let path: String
    let faces: [Face]
    let error: String?
}

func positions(_ region: VNFaceLandmarkRegion2D?, in box: CGRect) -> [[CGFloat]] {
    (region?.normalizedPoints ?? []).map { point in
        [box.minX + point.x * box.width, 1 - (box.minY + point.y * box.height)]
    }
}

func centre(_ points: [[CGFloat]]) -> [CGFloat]? {
    guard !points.isEmpty else { return nil }
    let count = CGFloat(points.count)
    return [points.map { $0[0] }.reduce(0, +) / count, points.map { $0[1] }.reduce(0, +) / count]
}

let names = Array(CommandLine.arguments.dropFirst())
guard !names.isEmpty else { fatalError("Pass one or more cropped portrait paths.") }
let images = names.map { path in
    let request = VNDetectFaceLandmarksRequest()
    request.revision = VNDetectFaceLandmarksRequestRevision3
    request.usesCPUOnly = true
    do {
        let handler = VNImageRequestHandler(url: URL(fileURLWithPath: path), orientation: .up)
        try handler.perform([request])
        let faces = (request.results ?? []).map { observation in
            let box = observation.boundingBox
            let marks = observation.landmarks
            let eyes = [centre(positions(marks?.leftEye, in: box)), centre(positions(marks?.rightEye, in: box))]
                .compactMap { $0 }.sorted { $0[0] < $1[0] }
            return Face(confidence: observation.confidence,
                        bounds: [box.minX, 1 - box.maxY, box.width, box.height],
                        yaw: observation.yaw?.doubleValue, roll: observation.roll?.doubleValue,
                        eyes: eyes, jaw: positions(marks?.faceContour, in: box),
                        nose: positions(marks?.nose, in: box), lips: positions(marks?.outerLips, in: box))
        }
        return Picture(path: path, faces: faces, error: nil)
    } catch {
        return Picture(path: path, faces: [], error: error.localizedDescription)
    }
}
FileHandle.standardOutput.write(try JSONEncoder().encode(images))
