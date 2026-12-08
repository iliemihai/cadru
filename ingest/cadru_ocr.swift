// Cadru OCR + Face Detection using Apple Vision (local, offline).
// Output JSON per image filename:
// {
//   "000.jpg": {
//     "lines": [{"t": text, "x": left, "y": top, "w": width, "h": height, "conf": confidence}],
//     "faces": [{"x": left, "y": top, "w": width, "h": height}]
//   }
// }
// All coordinates are normalized [0, 1] with top-left origin (y = 0 at top, y = 1 at bottom).
import AppKit
import Foundation
import Vision

func clamp01(_ v: Double) -> Double {
    if v < 0.0 { return 0.0 }
    if v > 1.0 { return 1.0 }
    return (v * 10000.0).rounded() / 10000.0
}

guard CommandLine.arguments.count >= 2 else {
    FileHandle.standardError.write(Data("Usage: cadru_ocr <dir> [fast|accurate]\n".utf8))
    exit(2)
}

let dir = CommandLine.arguments[1]
let accurate = CommandLine.arguments.count > 2 && CommandLine.arguments[2] == "accurate"
let allowedExts = Set(["jpg", "jpeg", "png"])
let files = (try? FileManager.default.contentsOfDirectory(atPath: dir))?
    .filter { name in
        let ext = (name as NSString).pathExtension.lowercased()
        return allowedExts.contains(ext)
    }
    .sorted() ?? []

var out: [String: [String: Any]] = [:]
let lock = NSLock()

DispatchQueue.concurrentPerform(iterations: files.count) { i in
    let f = files[i]
    var lines: [[String: Any]] = []
    var faces: [[String: Any]] = []

    if let img = NSImage(contentsOfFile: dir + "/" + f),
       let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) {
        let textReq = VNRecognizeTextRequest()
        textReq.recognitionLevel = accurate ? .accurate : .fast
        textReq.usesLanguageCorrection = accurate

        let faceReq = VNDetectFaceRectanglesRequest()

        let handler = VNImageRequestHandler(cgImage: cg, options: [:])
        do {
            try handler.perform([textReq, faceReq])
        } catch {
            try? handler.perform([textReq])
            try? handler.perform([faceReq])
        }

        for obs in textReq.results ?? [] {
            guard let c = obs.topCandidates(1).first, c.confidence > 0.4 else { continue }
            let b = obs.boundingBox
            lines.append([
                "t": c.string,
                "x": clamp01(Double(b.minX)),
                "y": clamp01(Double(1.0 - b.maxY)),
                "w": clamp01(Double(b.width)),
                "h": clamp01(Double(b.height)),
                "conf": clamp01(Double(c.confidence)),
            ])
        }

        for fobs in faceReq.results ?? [] {
            let b = fobs.boundingBox
            faces.append([
                "x": clamp01(Double(b.minX)),
                "y": clamp01(Double(1.0 - b.maxY)),
                "w": clamp01(Double(b.width)),
                "h": clamp01(Double(b.height)),
            ])
        }
    }

    lock.lock()
    out[f] = [
        "lines": lines,
        "faces": faces,
    ]
    lock.unlock()
}

let data = try! JSONSerialization.data(withJSONObject: out, options: [.sortedKeys])
FileHandle.standardOutput.write(data)
