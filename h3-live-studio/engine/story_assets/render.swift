import AppKit
import CoreGraphics
import Foundation
import Metal
import SceneKit
import simd

// The origin is the center of the vehicle. +z is forward, and the camera
// starts behind this center before traveling down the driver's (left) side.
struct BodySpec {
    let length, width, wheelbase, radius, belt: Float
    let roof: [(z: Float, height: Float, width: Float)]

    static let choices: [String: BodySpec] = [
        "coupe": BodySpec(length: 4.55, width: 1.91, wheelbase: 2.68, radius: 0.35, belt: 0.87,
                          roof: [(-0.76, 0, 0.90), (-0.37, 0.46, 0.74), (0.08, 0.51, 0.72), (0.48, 0, 0.91)]),
        "sedan": BodySpec(length: 4.87, width: 1.89, wheelbase: 2.91, radius: 0.35, belt: 0.91,
                          roof: [(-0.66, 0, 0.91), (-0.42, 0.53, 0.78), (0.15, 0.54, 0.76), (0.52, 0, 0.89)]),
        "suv": BodySpec(length: 4.81, width: 2.01, wheelbase: 2.85, radius: 0.41, belt: 1.14,
                        roof: [(-0.88, 0, 0.96), (-0.77, 0.70, 0.85), (0.18, 0.73, 0.83), (0.48, 0, 0.92)]),
        "pickup": BodySpec(length: 5.25, width: 2.08, wheelbase: 3.30, radius: 0.40, belt: 1.06,
                           roof: [(-0.26, 0, 0.92), (-0.19, 0.68, 0.83), (0.22, 0.71, 0.82), (0.53, 0, 0.93)]),
        "wagon": BodySpec(length: 4.70, width: 1.87, wheelbase: 2.81, radius: 0.34, belt: 0.93,
                          roof: [(-0.88, 0, 0.92), (-0.72, 0.58, 0.82), (0.16, 0.62, 0.77), (0.51, 0, 0.86)])
    ]
}

func pigment(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat) -> NSColor {
    NSColor(srgbRed: r, green: g, blue: b, alpha: 1)
}

func material(_ color: NSColor, metal: CGFloat = 0, rough: CGFloat = 0.71,
              glow: CGFloat = 0) -> SCNMaterial {
    let mat = SCNMaterial()
    mat.lightingModel = .physicallyBased
    mat.diffuse.contents = color
    mat.metalness.contents = metal
    mat.roughness.contents = rough
    mat.isDoubleSided = true
    if glow > 0 {
        mat.emission.contents = color
        mat.emission.intensity = glow
    }
    return mat
}

let paintColors = [
    "blue": pigment(0.058, 0.238, 0.467),
    "red": pigment(0.72, 0.061, 0.050),
    "silver": pigment(0.65, 0.69, 0.72),
    "green": pigment(0.098, 0.43, 0.31),
    "black": pigment(0.043, 0.049, 0.057)
]
let rubber = material(pigment(0.032, 0.038, 0.043), rough: 0.74)
let blackTrim = material(pigment(0.055, 0.067, 0.079), metal: 0.28, rough: 0.46)
let chrome = material(pigment(0.57, 0.64, 0.69), metal: 0.76, rough: 0.27)
let glass = material(pigment(0.103, 0.177, 0.206), metal: 0.67, rough: 0.36)
let redLight = material(pigment(0.95, 0.036, 0.043), rough: 0.23, glow: 0.40)
let whiteLight = material(pigment(0.75, 0.91, 0.98), metal: 0.16, rough: 0.25, glow: 0.40)

func v(_ x: Float, _ y: Float, _ z: Float) -> SIMD3<Float> { SIMD3(x, y, z) }
func scn(_ p: SIMD3<Float>) -> SCNVector3 { SCNVector3(p.x, p.y, p.z) }

@discardableResult
func put(_ parent: SCNNode, _ geometry: SCNGeometry, _ mat: SCNMaterial,
         _ position: SIMD3<Float> = .zero) -> SCNNode {
    let node = SCNNode(geometry: geometry)
    geometry.materials = [mat]
    node.position = scn(position)
    parent.addChildNode(node)
    return node
}

@discardableResult
func block(_ parent: SCNNode, _ w: Float, _ h: Float, _ l: Float, _ p: SIMD3<Float>,
           _ mat: SCNMaterial, bevel: CGFloat = 0) -> SCNNode {
    put(parent, SCNBox(width: CGFloat(w), height: CGFloat(h), length: CGFloat(l),
                       chamferRadius: bevel), mat, p)
}

func prism(_ positions: [SIMD3<Float>], _ indices: [UInt32]) -> SCNGeometry {
    var normals = [SIMD3<Float>](repeating: .zero, count: positions.count)
    for i in stride(from: 0, to: indices.count, by: 3) {
        let a = Int(indices[i]), b = Int(indices[i + 1]), c = Int(indices[i + 2])
        let n = simd_cross(positions[b] - positions[a], positions[c] - positions[a])
        normals[a] += n
        normals[b] += n
        normals[c] += n
    }
    let vertices = SCNGeometrySource(vertices: positions.map(scn))
    let normalSource = SCNGeometrySource(normals: normals.map { scn(simd_length_squared($0) > 0 ? simd_normalize($0) : v(0, 1, 0)) })
    let indexData = indices.withUnsafeBytes { Data($0) }
    let triangles = SCNGeometryElement(data: indexData, primitiveType: .triangles,
                                       primitiveCount: indices.count / 3, bytesPerIndex: MemoryLayout<UInt32>.stride)
    return SCNGeometry(sources: [vertices, normalSource], elements: [triangles])
}

func sections(_ rings: [[SIMD3<Float>]], closed: Bool = true) -> SCNGeometry {
    let ringSize = rings[0].count
    var triangles = [UInt32]()
    for row in 0..<(rings.count - 1) {
        for column in 0..<(closed ? ringSize : ringSize - 1) {
            let a = UInt32(row * ringSize + column)
            let b = UInt32(row * ringSize + (column + 1) % ringSize)
            let c = a + UInt32(ringSize)
            let d = b + UInt32(ringSize)
            triangles.append(contentsOf: [a, b, d, a, d, c])
        }
    }
    if closed {
        let tail = UInt32((rings.count - 1) * ringSize)
        for i in 1..<(ringSize - 1) {
            let column = UInt32(i)
            triangles.append(contentsOf: [0, column + 1, column])
            triangles.append(contentsOf: [tail, tail + column, tail + column + 1])
        }
    }
    return prism(rings.flatMap { $0 }, triangles)
}

func quad(_ parent: SCNNode, _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ d: SIMD3<Float>,
          _ mat: SCNMaterial) {
    put(parent, prism([a, b, c, d], [0, 1, 2, 0, 2, 3]), mat)
}

func rod(_ parent: SCNNode, _ start: SIMD3<Float>, _ end: SIMD3<Float>,
         radius: CGFloat, _ mat: SCNMaterial) {
    let delta = end - start
    let cylinder = SCNCylinder(radius: radius, height: CGFloat(simd_length(delta)))
    cylinder.radialSegmentCount = 8
    let node = put(parent, cylinder, mat, (start + end) / 2)
    node.simdOrientation = simd_quatf(from: v(0, 1, 0), to: simd_normalize(delta))
}

func body(_ parent: SCNNode, _ s: BodySpec, _ color: SCNMaterial, _ style: String) {
    let halfLength = s.length / 2
    let halfWidth = s.width / 2
    let axle = s.wheelbase / 2
    var crossSections = [[SIMD3<Float>]]()
    for slice in 0...82 {
        let z = (Float(slice) / 41 - 1) * halfLength
        let fraction = abs(z) / halfLength
        let end = max(0, (fraction - 0.76) / 0.24)
        let width = halfWidth * (1 - 0.115 * end * end)
        let arcDistance = abs(abs(z) - axle)
        let arch = s.radius + 0.072
        var floor: Float = s.radius * 0.52
        if arcDistance < arch {
            floor = s.radius + sqrt(arch * arch - arcDistance * arcDistance)
        }
        let shoulder = s.belt - end * (z > 0 ? 0.15 : 0.09)
        // The underside follows the wheel openings on both sides.
        let mid = min(shoulder - 0.008, max(floor, shoulder * 0.72))
        let bottom = min(shoulder - 0.01, floor)
        let next: [SIMD3<Float>] = [
            v(-width * 0.84, bottom, z), v(width * 0.84, bottom, z),
            v(width * 0.98, bottom + 0.022, z), v(width, mid, z),
            v(width * 0.97, shoulder - 0.035, z), v(width * 0.87, shoulder, z),
            v(width * 0.53, shoulder + 0.029, z), v(-width * 0.53, shoulder + 0.029, z),
            v(-width * 0.87, shoulder, z), v(-width * 0.97, shoulder - 0.035, z),
            v(-width, mid, z), v(-width * 0.98, bottom + 0.022, z)
        ]
        crossSections.append(next)
    }
    put(parent, sections(crossSections), color)

    let roof = s.roof.map { v($0.width * halfWidth, s.belt + 0.034 + $0.height, $0.z * halfLength) }
    let roofShell = roof.map { [v(-$0.x, $0.y, $0.z), $0] }
    put(parent, sections(roofShell, closed: false), glass)
    let innerFirst = roof[1], innerLast = roof[2]
    let roofTop = [
        v(-innerFirst.x * 0.96, innerFirst.y + 0.033, innerFirst.z),
        v(innerFirst.x * 0.96, innerFirst.y + 0.033, innerFirst.z),
        v(innerLast.x * 0.96, innerLast.y + 0.033, innerLast.z),
        v(-innerLast.x * 0.96, innerLast.y + 0.033, innerLast.z)
    ]
    quad(parent, roofTop[0], roofTop[1], roofTop[2], roofTop[3], color)

    for side: Float in [-1, 1] {
        let perimeter = roof.map { v(side * $0.x, $0.y, $0.z) }
        let lowerRear = v(side * halfWidth * 0.91, s.belt + 0.025, roof[0].z)
        let lowerFront = v(side * halfWidth * 0.89, s.belt + 0.025, roof[3].z)
        quad(parent, lowerRear, perimeter[1], perimeter[2], lowerFront, glass)
        // The upper sill interrupts the glass at the pillars and follows the body.
        for (start, end) in zip(perimeter, perimeter.dropFirst()) {
            rod(parent, start + v(0, 0.016, 0), end + v(0, 0.016, 0), radius: 0.019, color)
        }
        rod(parent, lowerRear, lowerFront, radius: 0.016, chrome)
        let pillarTop = (perimeter[1] + perimeter[2]) / 2
        rod(parent, pillarTop, v(side * halfWidth * 0.916, s.belt, pillarTop.z - 0.035),
            radius: 0.029, blackTrim)
        let mirrorZ = roof[3].z - 0.16
        block(parent, 0.29, 0.105, 0.17, v(side * (halfWidth + 0.09), s.belt + 0.048, mirrorZ),
              color, bevel: 0.04)
        let firstHandle = roof[2].z - 0.38
        let handlePositions = style == "coupe" ? [firstHandle] : [firstHandle, firstHandle - 0.59]
        for z in handlePositions {
            block(parent, 0.026, 0.032, 0.15, v(side * halfWidth * 0.986, s.belt - 0.11, z),
                  chrome, bevel: 0.009)
        }
        rod(parent, v(side * halfWidth * 0.982, s.radius * 0.62, -axle + 0.49),
            v(side * halfWidth * 0.982, s.radius * 0.62, axle - 0.49), radius: 0.017, blackTrim)

        for frontRear: Float in [-1, 1] {
            let wheelCenter = v(side * (halfWidth - 0.14), s.radius, frontRear * axle)
            let tire = SCNCylinder(radius: CGFloat(s.radius), height: 0.28)
            tire.radialSegmentCount = 40
            put(parent, tire, rubber, wheelCenter).eulerAngles.z = .pi / 2
            let roundedEdge = SCNTorus(ringRadius: CGFloat(s.radius * 0.88), pipeRadius: CGFloat(s.radius * 0.10))
            roundedEdge.ringSegmentCount = 36
            roundedEdge.pipeSegmentCount = 9
            put(parent, roundedEdge, rubber, wheelCenter + v(side * 0.114, 0, 0)).eulerAngles.z = .pi / 2
            let rimFace = wheelCenter + v(side * 0.151, 0, 0)
            let rim = SCNTorus(ringRadius: CGFloat(s.radius * 0.73), pipeRadius: CGFloat(s.radius * 0.035))
            rim.ringSegmentCount = 36
            rim.pipeSegmentCount = 8
            put(parent, rim, chrome, rimFace).eulerAngles.z = .pi / 2

            let rotor = SCNCylinder(radius: CGFloat(s.radius * 0.70), height: 0.028)
            rotor.radialSegmentCount = 32
            put(parent, rotor, blackTrim, rimFace - v(side * 0.037, 0, 0)).eulerAngles.z = .pi / 2
            block(parent, 0.024, s.radius * 0.49, 0.11,
                  rimFace - v(side * 0.020, 0, s.radius * 0.51), redLight, bevel: 0.01)
            for spoke in 0..<5 {
                let angle = Float(spoke) * 2 * .pi / 5 + 0.15
                let hub = rimFace + v(0, cos(angle) * s.radius * 0.12, sin(angle) * s.radius * 0.12)
                for angleOffset: Float in [-0.075, 0.075] {
                    let tip = rimFace + v(0, cos(angle + angleOffset) * s.radius * 0.71, sin(angle + angleOffset) * s.radius * 0.71)
                    rod(parent, hub, tip, radius: CGFloat(s.radius * 0.032), chrome)
                }
            }
            let center = SCNCylinder(radius: CGFloat(s.radius * 0.19), height: 0.026)
            center.radialSegmentCount = 20
            put(parent, center, chrome, rimFace + v(side * 0.003, 0, 0)).eulerAngles.z = .pi / 2
        }
    }

    let rear = -halfLength - 0.013
    let front = halfLength + 0.012
    block(parent, s.width * 0.87, 0.135, 0.083, v(0, s.belt * 0.37, rear), blackTrim, bevel: 0.03)
    block(parent, s.width * 0.72, 0.100, 0.062, v(0, s.belt * 0.48, front), blackTrim, bevel: 0.023)
    block(parent, 0.32, 0.094, 0.018, v(0, s.belt * 0.58, rear - 0.04), blackTrim, bevel: 0.009)
    let rearBar = style == "coupe" || style == "suv"
    if rearBar {
        block(parent, s.width * 0.84, 0.040, 0.054, v(0, s.belt - 0.13, rear), redLight, bevel: 0.019)
    }
    for side: Float in [-1, 1] {
        if !rearBar {
            block(parent, s.width * 0.23, style == "pickup" ? 0.23 : 0.10, 0.056,
                  v(side * s.width * 0.321, s.belt - (style == "pickup" ? 0.2 : 0.145), rear),
                  redLight, bevel: 0.022)
        }
        block(parent, s.width * 0.23, 0.044, 0.047,
              v(side * s.width * 0.312, s.belt - 0.185, front), whiteLight, bevel: 0.021)
        if style == "pickup" {
            let bed = s.length * 0.30
            block(parent, 0.062, 0.16, bed, v(side * s.width * 0.454, s.belt + 0.04, rear + bed / 2),
                  color, bevel: 0.02)
        }
        if style == "wagon" {
            rod(parent, v(side * innerFirst.x * 0.78, innerFirst.y + 0.073, innerFirst.z + 0.10),
                v(side * innerLast.x * 0.78, innerLast.y + 0.073, innerLast.z - 0.16),
                radius: 0.021, chrome)
        }
    }
    if style == "pickup" {
        block(parent, s.width * 0.82, 0.017, s.length * 0.29,
              v(0, s.belt + 0.039, rear + s.length * 0.16), blackTrim, bevel: 0.005)
    }
}

func ramp(_ colors: [(CGFloat, NSColor)], emphatic: Bool = false) -> CGImage {
    let width = 512, height = 256
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                            bytesPerRow: width * 4, space: space,
                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    let gradient = CGGradient(colorsSpace: space, colors: colors.map { $0.1.cgColor } as CFArray,
                              locations: colors.map(\.0))!
    context.drawLinearGradient(gradient, start: CGPoint(x: 0, y: 0), end: CGPoint(x: 0, y: height),
                               options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
    if emphatic {
        for offset in [5, 154, 330] {
            context.setFillColor(pigment(0.85, 0.92, 0.98).withAlphaComponent(0.56).cgColor)
            context.fill(CGRect(x: offset, y: 145, width: 42, height: 29))
        }
    }
    return context.makeImage()!
}

func light(_ parent: SCNNode, _ color: NSColor, intensity: CGFloat, at: SIMD3<Float>, shadow: Bool = false) {
    let node = SCNNode()
    let lamp = SCNLight()
    lamp.type = .directional
    lamp.color = color
    lamp.intensity = intensity
    lamp.castsShadow = shadow
    lamp.shadowRadius = 3
    lamp.shadowSampleCount = 10
    lamp.shadowMapSize = CGSize(width: 1024, height: 1024)
    lamp.automaticallyAdjustsShadowProjection = false
    lamp.orthographicScale = 12
    lamp.shadowColor = NSColor(white: 0, alpha: 0.43)
    node.light = lamp
    node.position = scn(at)
    node.look(at: SCNVector3Zero)
    parent.addChildNode(node)
}

func contactShadow(_ parent: SCNNode) {
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    let context = CGContext(data: nil, width: 128, height: 128, bitsPerComponent: 8,
                            bytesPerRow: 512, space: space,
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    let colors = [pigment(0.04, 0.05, 0.06).withAlphaComponent(0.75).cgColor, NSColor.clear.cgColor]
    let gradient = CGGradient(colorsSpace: space, colors: colors as CFArray, locations: [0, 1])!
    let center = CGPoint(x: 64, y: 64)
    context.drawRadialGradient(gradient, startCenter: center, startRadius: 19, endCenter: center,
                               endRadius: 64, options: [.drawsBeforeStartLocation])
    let mat = SCNMaterial()
    mat.lightingModel = .constant
    mat.diffuse.contents = context.makeImage()!
    mat.writesToDepthBuffer = false
    mat.isDoubleSided = true
    let shadow = put(parent, SCNPlane(width: 4.8, height: 6.4), mat, v(0, 0.008, 0))
    shadow.eulerAngles.x = -.pi / 2
    shadow.renderingOrder = 1
}

func studio(_ scene: SCNScene) {
    let root = scene.rootNode
    let sky = ramp([(0, pigment(0.63, 0.70, 0.73)), (0.53, pigment(0.95, 0.94, 0.89)), (1, pigment(0.30, 0.54, 0.73))], emphatic: true)
    scene.background.contents = pigment(0.76, 0.83, 0.87)
    scene.lightingEnvironment.contents = sky
    scene.lightingEnvironment.intensity = 1.1
    let paving = material(pigment(0.50, 0.52, 0.54), metal: 0.11, rough: 0.37)
    let seam = material(pigment(0.27, 0.29, 0.30))
    let wall = material(pigment(0.57, 0.61, 0.63))
    let panels = material(pigment(0.72, 0.75, 0.75), metal: 0.35, rough: 0.56)
    let granite = material(pigment(0.15, 0.20, 0.23), metal: 0.10)
    let tint = material(pigment(0.18, 0.32, 0.40), metal: 0.5, rough: 0.27)
    let luminous = material(pigment(0.78, 0.90, 0.96), metal: 0.05, rough: 0.30, glow: 0.78)
    block(root, 105, 0.14, 100, v(0, -0.078, 0), paving)
    for i in -9...9 {
        block(root, 58, 0.002, 0.010, v(0, -0.006, Float(i) * 2.7), seam)
        block(root, 0.010, 0.002, 58, v(Float(i) * 2.7, -0.006, 0), seam)
    }
    block(root, 10, 7.1, 50, v(12.4, 3.51, 4.7), wall, bevel: 0.043)
    block(root, 5.9, 0.23, 47, v(9.9, 5.63, 4.54), granite, bevel: 0.055)
    block(root, 0.039, 3.05, 47, v(7.365, 5.18, 4.7), panels)
    // The ceiling and continuous light fixtures stay in-frame during the move.
    block(root, 28, 0.30, 84, v(0, 5.88, 15), granite)
    block(root, 0.22, 5.86, 84, v(7.42, 2.82, 15), wall)
    block(root, 28, 5.84, 0.4, v(0, 2.84, 49), panels)
    for rail: Float in [-6.05, -3.02, 0.0, 3.02, 6.03] {
        block(root, 0.16, 0.043, 72, v(rail, 5.694, 14), luminous)
    }
    for index in -10...22 {
        let z = Float(index) * 2.21 + 2
        block(root, 0.065, 2.56, 2.13, v(7.34, 1.31, z), tint, bevel: 0.012)
        block(root, 0.14, 3.13, 0.13, v(7.28, 1.63, z - 1.1), panels)
        block(root, 0.14, 2.99, 0.023, v(7.28, 5.16, z - 1.1), seam)
        block(root, 0.14, 0.019, 2.20, v(7.28, 4.65, z), seam)
    }
    let curb = material(pigment(0.65, 0.66, 0.63))
    block(root, 0.31, 0.16, 36, v(6.74, 0.04, 3), curb, bevel: 0.026)
    block(root, 0.007, 0.002, 22, v(-4.3, -0.003, 1), curb)
    light(root, pigment(1.0, 0.91, 0.80), intensity: 1250, at: v(-3.5, 7.0, 5.0), shadow: true)
    light(root, pigment(0.71, 0.84, 1.0), intensity: 620, at: v(-7, 3, -8))
}

func terrain(_ parent: SCNNode, z: Float, height: Float, phase: Float, color: NSColor) {
    var rings = [[SIMD3<Float>]]()
    for i in -27...27 {
        let x = Float(i) * 4
        let y = height * (0.32 + 0.25 * sin(x / 18 + phase) + 0.19 * sin(x / 8 - phase) + 0.09 * cos(x / 3.6))
        rings.append([v(x, -4, z), v(x, y, z), v(x, y * 0.55, z + 9), v(x, -4, z + 12)])
    }
    put(parent, sections(rings), material(color, rough: 1))
}

func coast(_ scene: SCNScene) {
    let root = scene.rootNode
    let sky = ramp([(0, pigment(0.34, 0.50, 0.53)), (0.52, pigment(0.94, 0.83, 0.65)), (1, pigment(0.36, 0.65, 0.79))])
    scene.background.contents = sky
    scene.lightingEnvironment.contents = sky
    scene.lightingEnvironment.intensity = 1.16
    let road = material(pigment(0.28, 0.30, 0.31), rough: 0.75)
    let cream = material(pigment(0.69, 0.65, 0.53))
    let yellow = material(pigment(0.83, 0.67, 0.22))
    let sea = material(pigment(0.10, 0.43, 0.59), metal: 0.18, rough: 0.47)
    let barrier = material(pigment(0.55, 0.58, 0.55), metal: 0.68, rough: 0.37)
    let rock = material(pigment(0.39, 0.39, 0.31), rough: 0.91)

    block(root, 13.7, 1.5, 112, v(-0.63, -0.76, 5), road)
    block(root, 1.4, 0.9, 111, v(6.32, -0.52, 6), rock)
    block(root, 186, 0.52, 240, v(101, -0.92, 28), sea)
    for offset: Float in [-0.13, 0.13] {
        block(root, 0.064, 0.003, 112, v(-4.04 + offset, -0.005, 5), yellow)
    }
    block(root, 0.086, 0.003, 112, v(5.34, -0.005, 5), cream)
    for i in -15...21 {
        let z = Float(i) * 2.28
        block(root, 0.107, 0.72, 0.13, v(6.07, 0.36, z), barrier, bevel: 0.013)
        block(root, 0.03, 0.062, 0.14, v(6.01, 0.63, z), cream, bevel: 0.007)
        let size = Float(i.magnitude % 4) * 0.05 + 0.19
        let stone = SCNSphere(radius: CGFloat(size))
        stone.segmentCount = 7
        let piece = put(root, stone, rock, v(6.58 + size, -0.115, z - 0.43))
        piece.scale = SCNVector3(1.65, 0.7, 1.6)
    }
    block(root, 0.15, 0.14, 100, v(6.0, 0.43, 9), barrier, bevel: 0.028)
    block(root, 0.13, 0.063, 100, v(6.0, 0.68, 9), barrier, bevel: 0.017)
    for (offset, height, color) in [
        (Float(132), Float(10.2), pigment(0.43, 0.55, 0.57)),
        (Float(94), Float(6.5), pigment(0.34, 0.44, 0.41)),
        (Float(74), Float(5.2), pigment(0.30, 0.36, 0.30))
    ] {
        let node = SCNNode()
        node.eulerAngles.y = .pi / 2 * 0.86
        root.addChildNode(node)
        terrain(node, z: offset, height: height, phase: height, color: color)
    }
    light(root, pigment(1.0, 0.86, 0.69), intensity: 1280, at: v(-8, 7, -6), shadow: true)
    light(root, pigment(0.62, 0.81, 1.0), intensity: 535, at: v(-5, 5, 9))
}

struct CameraKey: Decodable {
    let time: Double
    let azimuth: Double
    let distanceScale: Double?

    var scale: Double { distanceScale ?? 1 }
}

func cameraTrack(_ at: Double, _ keys: [CameraKey]) -> CameraKey {
    guard let first = keys.first, let last = keys.last else {
        return CameraKey(time: 0, azimuth: 35, distanceScale: 1.05)
    }
    if at <= first.time { return first }
    if at >= last.time { return last }
    for (a, b) in zip(keys, keys.dropFirst()) where at <= b.time {
        let fraction = (at - a.time) / (b.time - a.time)
        return CameraKey(time: at,
                         azimuth: a.azimuth + (b.azimuth - a.azimuth) * fraction,
                         distanceScale: a.scale + (b.scale - a.scale) * fraction)
    }
    return last
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

func main() {
    var args: [String: String] = [:]
    let input = Array(CommandLine.arguments.dropFirst())
    guard input.count % 2 == 0 else { fail("Expected a value for every option.") }
    for index in stride(from: 0, to: input.count, by: 2) {
        let name = input[index]
        guard ["--vehicle", "--paint", "--environment", "--width", "--height", "--fps", "--seconds",
               "--frames", "--start", "--camera"].contains(name), args[name] == nil else {
            fail("Unknown or repeated option: " + name)
        }
        args[name] = input[index + 1]
    }
    let vehicle = args["--vehicle"] ?? "coupe"
    let paint = args["--paint"] ?? "blue"
    let environment = args["--environment"] ?? "studio"
    guard let spec = BodySpec.choices[vehicle], let color = paintColors[paint],
          ["studio", "coast"].contains(environment),
          let width = Int(args["--width"] ?? "384"), (64...1920).contains(width),
          let height = Int(args["--height"] ?? "256"), (64...1080).contains(height),
          let fps = Int(args["--fps"] ?? "24"), (1...60).contains(fps),
          let seconds = Double(args["--seconds"] ?? "15"), seconds.isFinite, seconds > 0, seconds <= 120,
          let start = Double(args["--start"] ?? "0"), start.isFinite, start >= 0 else {
        fail("Invalid body, paint, environment or render format.")
    }
    let frameCount = Int(args["--frames"] ?? String(Int((seconds * Double(fps)).rounded())))
    guard let frameCount, frameCount > 0, frameCount <= 7200 else { fail("Invalid frame count.") }

    let defaultTrack = [
        CameraKey(time: 0, azimuth: 34, distanceScale: 1.08),
        CameraKey(time: 3, azimuth: 47, distanceScale: 1.065),
        CameraKey(time: 5, azimuth: 59, distanceScale: 1.05),
        CameraKey(time: 8, azimuth: 74, distanceScale: 1.03),
        CameraKey(time: 12, azimuth: 87, distanceScale: 1.01),
        CameraKey(time: 15, azimuth: 91, distanceScale: 1.0)
    ]
    let keys: [CameraKey]
    if let path = args["--camera"] {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
              let decoded = try? JSONDecoder().decode([CameraKey].self, from: data),
              decoded.count >= 2,
              decoded.allSatisfy({ $0.time.isFinite && $0.azimuth.isFinite && (0.8...2).contains($0.scale) }),
              zip(decoded, decoded.dropFirst()).allSatisfy({ $0.time < $1.time }) else {
            fail("Camera JSON must contain at least two strictly ordered time/azimuth pairs.")
        }
        keys = decoded
    } else {
        keys = defaultTrack
    }
    guard let device = MTLCreateSystemDefaultDevice() else { fail("Metal device unavailable.") }
    let scene = SCNScene()
    if environment == "coast" { coast(scene) } else { studio(scene) }
    contactShadow(scene.rootNode)
    let car = SCNNode()
    car.name = vehicle
    scene.rootNode.addChildNode(car)
    body(car, spec, material(color, metal: 0.53, rough: 0.29), vehicle)

    let camera = SCNNode()
    let optics = SCNCamera()
    optics.fieldOfView = 35.0
    optics.zNear = 0.12
    optics.zFar = 210
    optics.wantsHDR = false
    camera.camera = optics
    scene.rootNode.addChildNode(camera)
    let renderer = SCNRenderer(device: device, options: nil)
    renderer.scene = scene
    renderer.pointOfView = camera
    renderer.autoenablesDefaultLighting = false

    let target = v(0, 0.74, 0)
    let output = FileHandle.standardOutput
    let frameSize = CGSize(width: width, height: height)
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    let bytesPerRow = width * 4
    let info = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
    var pixels = Data(count: bytesPerRow * height)
    for i in 0..<frameCount {
        autoreleasepool {
            let time = start + Double(i) / Double(fps)
            let key = cameraTrack(time, keys)
            // The sets are dressed for one camera side. Reflect the virtual set in the
            // exported image for a left-facing source, keeping the staging in view.
            let angle = Float(abs(key.azimuth) * .pi / 180)
            let range = 6.9 * Float(key.scale)
            camera.position = scn(v(-range * sin(angle), 1.76, -range * cos(angle)))
            camera.look(at: scn(target))
            let snapshot = renderer.snapshot(atTime: time, with: frameSize, antialiasingMode: .multisampling2X)
            guard let frame = snapshot.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
                fail("Could not take a SceneKit frame.")
            }
            pixels.withUnsafeMutableBytes { bytes in
                guard let context = CGContext(data: bytes.baseAddress, width: width, height: height,
                                              bitsPerComponent: 8, bytesPerRow: bytesPerRow,
                                              space: space, bitmapInfo: info) else { fail("Could not create frame context.") }
                if key.azimuth < 0 {
                    context.translateBy(x: CGFloat(width), y: 0)
                    context.scaleBy(x: -1, y: 1)
                }
                context.draw(frame, in: CGRect(origin: .zero, size: frameSize))
            }
            output.write(pixels)
        }
    }
}

main()
