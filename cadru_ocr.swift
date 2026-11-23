// Cadru: citește textul din toate imaginile .jpg dintr-un folder, cu Apple Vision (local, fără internet).
// Ieșire JSON: {"000.jpg": [{"t": text, "h": înălțimea rândului, "y": poziția verticală}], ...}
// h și y sunt fracțiuni din înălțimea imaginii; y = 0 sus, 1 jos.
import AppKit
import Foundation
import Vision

let dir = CommandLine.arguments[1]
let accurate = CommandLine.arguments.count > 2 && CommandLine.arguments[2] == "accurate"   // precis: de ~10× mai lent, cifre corecte
let files = (try? FileManager.default.contentsOfDirectory(atPath: dir))?.filter { $0.hasSuffix(".jpg") }.sorted() ?? []
var out: [String: [[String: Any]]] = [:]
let lock = NSLock()
DispatchQueue.concurrentPerform(iterations: files.count) { i in
    let f = files[i]
    var lines: [[String: Any]] = []
    if let img = NSImage(contentsOfFile: dir + "/" + f),
       let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = accurate ? .accurate : .fast
        req.usesLanguageCorrection = accurate
        try? VNImageRequestHandler(cgImage: cg).perform([req])
        for obs in req.results ?? [] {
            guard let c = obs.topCandidates(1).first, c.confidence > 0.4 else { continue }
            let b = obs.boundingBox
            lines.append(["t": c.string, "h": Double(b.height), "y": Double(1 - b.midY)])
        }
    }
    lock.lock(); out[f] = lines; lock.unlock()
}
let data = try! JSONSerialization.data(withJSONObject: out, options: [.sortedKeys])
FileHandle.standardOutput.write(data)
