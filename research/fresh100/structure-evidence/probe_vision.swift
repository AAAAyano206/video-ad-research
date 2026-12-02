import Foundation
import Vision
import CoreVideo

let path = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let detections = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
let stride = Int(CommandLine.arguments[3])!
let manager = FileManager.default
try manager.createDirectory(at: detections, withIntermediateDirectories: true)
let frames = try manager.contentsOfDirectory(at: path, includingPropertiesForKeys: nil)
    .filter { $0.pathExtension == "png" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
let foreground = VNGenerateForegroundInstanceMaskRequest()
let body = VNDetectHumanBodyPoseRequest()
let face = VNDetectFaceLandmarksRequest()
var observations: [[String: Any]] = []
for (index, file) in frames.enumerated() where index % stride == 0 || index == frames.count - 1 {
    let handler = VNImageRequestHandler(url: file)
    do {
        try handler.perform([foreground, body, face])
        var row: [String: Any] = ["frame": index]
        if let found = foreground.results?.first {
            let mask = found.instanceMask
            CVPixelBufferLockBaseAddress(mask, .readOnly)
            let width = CVPixelBufferGetWidth(mask)
            let height = CVPixelBufferGetHeight(mask)
            let rowBytes = CVPixelBufferGetBytesPerRow(mask)
            var data = Data()
            if let address = CVPixelBufferGetBaseAddress(mask) {
                let bytes = address.assumingMemoryBound(to: UInt8.self)
                for y in 0 ..< height {
                    data.append(UnsafeBufferPointer(start: bytes + rowBytes * y, count: width))
                }
            }
            CVPixelBufferUnlockBaseAddress(mask, .readOnly)
            let filename = String(format: "%03d.mask", index)
            try data.write(to: detections.appendingPathComponent(filename))
            row["mask"] = [width, height]
            row["ids"] = Array(found.allInstances)
        }
        row["bones"] = (body.results ?? []).compactMap { pose -> [String: [Double]]? in
            guard let joints = try? pose.recognizedPoints(.all) else { return nil }
            return Dictionary(uniqueKeysWithValues: joints.map { key, point in
                (key.rawValue.rawValue, [point.location.x, 1 - point.location.y, Double(point.confidence)])
            })
        }
        row["faces"] = (face.results ?? []).map { f -> [String: Any] in
            let r = f.boundingBox
            var detail: [String: Any] = ["bbox": [r.minX, 1-r.maxY, r.width, r.height],
                "confidence": f.confidence, "has_landmarks": f.landmarks != nil]
            if let yaw = f.yaw { detail["yaw_rad"] = yaw.doubleValue }
            return detail
        }
        observations.append(row)
    } catch {
        observations.append(["frame": index, "error": String(describing: error)])
    }
}
let json = try JSONSerialization.data(withJSONObject: observations, options: [.prettyPrinted, .sortedKeys])
try json.write(to: detections.appendingPathComponent("vision.json"))
