// Model files on the phone: GGUF files in the app's storage, downloaded in a way that survives
// anything. The download writes straight into a .part file and every attempt continues from its
// size (HTTP Range), so a dropped connection, a closed app or a crash never starts over.

import Foundation

struct ModelSource {
    let url: URL
    let file: String
    let bytes: Int64?
}

final class ModelStore {
    static let shared = ModelStore()

    let folder: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let dir = base.appendingPathComponent("models", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        var d = dir
        try? d.setResourceValues(values)
        return dir
    }()

    private var current: Downloader?
    private let lock = NSLock()

    static func safeName(_ id: String) -> String {
        String(id.map { $0.isLetter || $0.isNumber || $0 == "." || $0 == "-" || $0 == "_" ? $0 : "-" }.prefix(100))
    }
    func path(for id: String) -> URL { folder.appendingPathComponent(Self.safeName(id) + ".gguf") }
    private func partPath(for id: String) -> URL { folder.appendingPathComponent(Self.safeName(id) + ".gguf.part") }

    func has(_ id: String) -> Bool { FileManager.default.fileExists(atPath: path(for: id).path) }

    func size(of id: String) -> Int64 {
        (try? FileManager.default.attributesOfItem(atPath: path(for: id).path)[.size] as? Int64) ?? 0
    }

    func delete(_ id: String) {
        try? FileManager.default.removeItem(at: path(for: id))
        try? FileManager.default.removeItem(at: partPath(for: id))
    }

    var freeSpace: Int64 {
        let v = try? folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return v?.volumeAvailableCapacityForImportantUsage ?? 0
    }

    func cancel() {
        lock.lock(); let d = current; lock.unlock()
        d?.cancel()
    }

    /// Download `src` as model `id`, continuing an earlier attempt. progress(done, total).
    func download(_ id: String, from src: ModelSource, trust: TrustPolicy,
                  progress: @escaping (Int64, Int64) -> Void) async throws {
        if has(id) { return }
        let part = partPath(for: id)
        if !FileManager.default.fileExists(atPath: part.path) {
            FileManager.default.createFile(atPath: part.path, contents: nil)
        }
        let have = (try? FileManager.default.attributesOfItem(atPath: part.path)[.size] as? Int64) ?? 0
        if let total = src.bytes, total - have > freeSpace {
            throw AIError("not enough free space on the phone: this model needs \(fmt(total - have)) more, \(fmt(freeSpace)) is free")
        }
        var attempt = 0
        while true {
            attempt += 1
            let d = Downloader(url: src.url, file: part, trust: trust, progress: progress)
            lock.lock(); current = d; lock.unlock()
            do {
                try await d.run()
                lock.lock(); current = nil; lock.unlock()
                break
            } catch {
                lock.lock(); current = nil; lock.unlock()
                if d.cancelled { throw AIError("download stopped (the finished part is kept)") }
                if let e = error as? AIError, e.message.hasPrefix("server") { throw e }
                if attempt >= 8 { throw AIError("download failed after \(attempt) tries: \(error.localizedDescription)") }
                try await Task.sleep(nanoseconds: UInt64(min(attempt, 5)) * 2_000_000_000)
            }
        }
        // Check it is a GGUF file of the right size, then put it in place.
        let got = (try? FileManager.default.attributesOfItem(atPath: part.path)[.size] as? Int64) ?? 0
        if let total = src.bytes, got != total {
            if got > total { try? FileManager.default.removeItem(at: part) }
            throw AIError("the download ended at \(fmt(got)) of \(fmt(total)); press Download again to continue")
        }
        let h = try FileHandle(forReadingFrom: part)
        let magic = try h.read(upToCount: 4) ?? Data()
        try h.close()
        if magic != Data("GGUF".utf8) {
            try? FileManager.default.removeItem(at: part)
            throw AIError("that link is not a GGUF model file")
        }
        try FileManager.default.moveItem(at: part, to: path(for: id))
    }
}

func fmt(_ b: Int64) -> String {
    b >= 1_000_000_000 ? String(format: "%.2f GB", Double(b) / 1e9) : String(format: "%.0f MB", Double(b) / 1e6)
}

/// Which servers to trust: Hugging Face normally, and the laptop (its own certificate).
struct TrustPolicy {
    let laptopHost: String?
}

private final class Downloader: NSObject, URLSessionDataDelegate {
    let url: URL
    let file: URL
    let trust: TrustPolicy
    let progress: (Int64, Int64) -> Void
    private var handle: FileHandle?
    private var have: Int64 = 0
    private var total: Int64 = 0
    private var lastReport = Date.distantPast
    private var continuation: CheckedContinuation<Void, Error>?
    private var session: URLSession?
    private var task: URLSessionDataTask?
    private(set) var cancelled = false
    private var failure: Error?

    init(url: URL, file: URL, trust: TrustPolicy, progress: @escaping (Int64, Int64) -> Void) {
        self.url = url
        self.file = file
        self.trust = trust
        self.progress = progress
    }

    func cancel() {
        cancelled = true
        task?.cancel()
    }

    func run() async throws {
        let h = try FileHandle(forWritingTo: file)
        have = try h.seekToEnd().asInt64
        handle = h
        var req = URLRequest(url: url, timeoutInterval: 60)
        if have > 0 { req.setValue("bytes=\(have)-", forHTTPHeaderField: "Range") }
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 60
        config.waitsForConnectivity = false
        let q = OperationQueue()
        q.maxConcurrentOperationCount = 1
        let s = URLSession(configuration: config, delegate: self, delegateQueue: q)
        session = s
        try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
            continuation = c
            let t = s.dataTask(with: req)
            task = t
            t.resume()
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        guard let http = response as? HTTPURLResponse else { completionHandler(.cancel); return }
        if http.statusCode == 416 { // already complete
            total = have
            completionHandler(.cancel)
            return
        }
        if http.statusCode == 200 && have > 0 { // the server ignored the range: start over
            try? handle?.truncate(atOffset: 0)
            have = 0
        } else if http.statusCode != 200 && http.statusCode != 206 {
            failure = AIError("server answered \(http.statusCode) for \(url.lastPathComponent)")
            completionHandler(.cancel)
            return
        }
        total = response.expectedContentLength > 0 ? have + response.expectedContentLength : 0
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        do { try handle?.write(contentsOf: data) } catch {
            failure = AIError("could not save the download: \(error.localizedDescription)")
            dataTask.cancel()
            return
        }
        have += Int64(data.count)
        if Date().timeIntervalSince(lastReport) > 0.4 {
            lastReport = Date()
            progress(have, total)
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        try? handle?.synchronize()
        try? handle?.close()
        handle = nil
        session.finishTasksAndInvalidate()
        progress(have, total)
        let c = continuation
        continuation = nil
        if let failure { c?.resume(throwing: failure); return }
        if total > 0 && have >= total { c?.resume(); return }
        if let error, (error as NSError).code != NSURLErrorCancelled || cancelled { c?.resume(throwing: error); return }
        if total == 0 && error == nil { c?.resume(); return } // unknown size, finished
        c?.resume(throwing: error ?? AIError("connection closed early"))
    }

    func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        acceptLaptop(challenge, laptopHost: trust.laptopHost, completionHandler)
    }
}

/// The laptop serves HTTPS with its own certificate: trust it for the laptop's address only.
func acceptLaptop(_ challenge: URLAuthenticationChallenge, laptopHost: String?,
                  _ completionHandler: (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
    if challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
       let st = challenge.protectionSpace.serverTrust,
       let host = laptopHost, challenge.protectionSpace.host == host {
        completionHandler(.useCredential, URLCredential(trust: st))
    } else {
        completionHandler(.performDefaultHandling, nil)
    }
}

private extension UInt64 {
    var asInt64: Int64 { Int64(clamping: self) }
}
