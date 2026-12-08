// AI requests from the laptop: download, load, chat, delete. One at a time, in order.
// Before loading, the app checks that the model fits in the memory iOS lets it use, so a model
// that is too big gets a clear answer instead of iOS closing the app.

import Foundation
import UIKit

final class AIService: ObservableObject {
    static let shared = AIService()

    struct State {
        var model: String?
        var loading = false
        var downloading = false
        var progress = 0.0
        var text = ""
        var error: String?
        var crashed: String?
    }

    @Published private(set) var state = State()
    private var chain: Task<Void, Never>?
    private var currentId: Int?
    private let lock = NSLock()
    private static let loadingKey = "phonegpu.loadingModel"
    private static let contextSize = 4096

    init() {
        // A load that never finished: iOS closed the app while that model was loading.
        if let died = UserDefaults.standard.string(forKey: Self.loadingKey) {
            UserDefaults.standard.removeObject(forKey: Self.loadingKey)
            state.crashed = died
        }
    }

    func sendState() {
        let s = state
        var o: [String: Any] = [
            "loading": s.loading, "downloading": s.downloading, "progress": s.progress, "text": s.text,
            "engine": "native", "availableMB": Int(LlamaEngine.availableMemory / 1_048_576),
        ]
        o["model"] = s.model ?? NSNull()
        o["error"] = s.error ?? NSNull()
        o["crashed"] = s.crashed ?? NSNull()
        Link.shared.send(["type": "aiState", "state": o])
    }

    private func update(_ f: @escaping (inout State) -> Void) {
        DispatchQueue.main.async {
            f(&self.state)
            self.sendState()
        }
    }

    private func reply(_ id: Any?, _ o: [String: Any]) {
        var m = o
        m["type"] = "ai"
        m["id"] = id ?? NSNull()
        Link.shared.send(m)
    }

    func handle(_ m: [String: Any]) {
        let type = m["type"] as? String ?? ""
        let id = m["id"]
        if type == "aiStop" {
            let target = m["target"] as? Int
            lock.lock(); let cur = currentId; lock.unlock()
            if target == nil || target == cur {
                LlamaEngine.shared.requestStop()
                ModelStore.shared.cancel()
            }
            return
        }
        let previous = chain
        chain = Task {
            await previous?.value
            lock.lock(); currentId = id as? Int; lock.unlock()
            defer { lock.lock(); currentId = nil; lock.unlock() }
            do {
                try await run(type, m, id)
            } catch {
                let msg = error.localizedDescription
                update { $0.loading = false; $0.downloading = false; $0.error = msg }
                reply(id, ["kind": "error", "error": msg])
            }
        }
    }

    private func source(_ m: [String: Any]) throws -> ModelSource {
        guard let r = m["record"] as? [String: Any], let link = r["url"] as? String else {
            throw AIError("the laptop did not say where to get this model")
        }
        var url = URL(string: link)
        if link.hasPrefix("/"), let host = Link.shared.laptopHost {
            url = URL(string: "https://\(host):\(Link.port)\(link)") // a model file served by the laptop
        }
        guard let url else { throw AIError("bad model link: \(link)") }
        let bytes = (r["bytes"] as? NSNumber)?.int64Value
        return ModelSource(url: url, file: r["file"] as? String ?? url.lastPathComponent, bytes: bytes)
    }

    private func run(_ type: String, _ m: [String: Any], _ id: Any?) async throws {
        let model = m["model"] as? String
        switch type {
        case "aiCatalog":
            var cached: [String: Bool] = [:]
            for k in (m["check"] as? [String]) ?? [] { cached[k] = ModelStore.shared.has(k) }
            reply(id, ["kind": "done", "models": [], "cached": cached,
                       "availableMB": Int(LlamaEngine.availableMemory / 1_048_576),
                       "freeMB": Int(ModelStore.shared.freeSpace / 1_048_576)])
        case "aiDelete":
            guard let model else { throw AIError("no model given") }
            if LlamaEngine.shared.modelId == model {
                await LlamaEngine.shared.unload()
                update { $0.model = nil }
            }
            ModelStore.shared.delete(model)
            reply(id, ["kind": "done"])
        case "aiUnload":
            await LlamaEngine.shared.unload()
            update { $0.model = nil; $0.loading = false; $0.downloading = false; $0.progress = 0; $0.text = "" }
            reply(id, ["kind": "done"])
        case "aiDownload":
            guard let model else { throw AIError("no model given") }
            try await download(model, m, id)
            reply(id, ["kind": "done", "model": model])
        case "aiLoad", "chat":
            guard let model = model ?? LlamaEngine.shared.modelId else { throw AIError("no model given") }
            try await ensureLoaded(model, m, id)
            if type == "aiLoad" { reply(id, ["kind": "done", "model": model]); return }
            try await chat(model, m, id)
        default:
            break
        }
    }

    private func download(_ model: String, _ m: [String: Any], _ id: Any?) async throws {
        if ModelStore.shared.has(model) { return }
        let src = try source(m)
        await MainActor.run { UIApplication.shared.isIdleTimerDisabled = true }
        update { $0.downloading = true; $0.loading = false; $0.error = nil; $0.progress = 0; $0.text = "Starting the download…" }
        try await ModelStore.shared.download(model, from: src, trust: TrustPolicy(laptopHost: Link.shared.laptopHost)) { done, total in
            let t = total > 0 ? total : (src.bytes ?? 0)
            let p = t > 0 ? Double(done) / Double(t) : 0
            let text = "Downloading to the phone: \(fmt(done))" + (t > 0 ? " of \(fmt(t))" : "")
            self.update { $0.progress = p; $0.text = text }
            self.reply(id, ["kind": "progress", "progress": p, "text": text])
        }
        update { $0.downloading = false; $0.progress = 1; $0.text = "Downloaded" }
    }

    private func ensureLoaded(_ model: String, _ m: [String: Any], _ id: Any?) async throws {
        if LlamaEngine.shared.modelId == model { return }
        update { $0.loading = true; $0.error = nil; $0.progress = 0; $0.text = "Getting the model ready…" }
        try await download(model, m, id)
        await LlamaEngine.shared.unload()
        update { $0.model = nil }

        // Will it fit? The weights, plus room for the conversation and the GPU's working space.
        let size = ModelStore.shared.size(of: model)
        let need = UInt64(Double(size) * 1.12) + 350_000_000
        let avail = LlamaEngine.availableMemory
        if need > avail {
            update { $0.loading = false }
            throw AIError("\(model) needs about \(fmt(Int64(need))) of memory, but iOS lets this app use \(fmt(Int64(avail))) right now. Pick a smaller model, or close other apps and try again.")
        }

        update { $0.loading = true; $0.downloading = false; $0.progress = 0; $0.text = "Putting the model on the GPU…"; $0.crashed = nil }
        UserDefaults.standard.set(model, forKey: Self.loadingKey)
        defer { UserDefaults.standard.removeObject(forKey: Self.loadingKey) }
        try await LlamaEngine.shared.load(path: ModelStore.shared.path(for: model).path, id: model,
                                          contextSize: Self.contextSize) { p in
            self.update { $0.progress = p }
            self.reply(id, ["kind": "progress", "progress": p, "text": "Putting the model on the GPU…"])
        }
        let share = LlamaEngine.shared.gpuShare
        update { $0.model = model; $0.loading = false; $0.progress = 1; $0.text = share.map { "Ready (\($0))" } ?? "Ready" }
    }

    private func chat(_ model: String, _ m: [String: Any], _ id: Any?) async throws {
        let raw = (m["messages"] as? [[String: Any]]) ?? []
        let messages = raw.compactMap { d -> ChatMessage? in
            guard let role = d["role"] as? String else { return nil }
            if let s = d["content"] as? String { return ChatMessage(role: role, content: s) }
            if let parts = d["content"] as? [[String: Any]] {
                return ChatMessage(role: role, content: parts.compactMap { $0["text"] as? String }.joined(separator: "\n"))
            }
            return nil
        }
        let maxTokens = (m["max_tokens"] as? Int) ?? 1024
        let temperature = (m["temperature"] as? Double) ?? 0.7
        var stop: [String] = []
        if let s = m["stop"] as? String { stop = [s] } else if let s = m["stop"] as? [String] { stop = s }
        await MainActor.run { UIApplication.shared.isIdleTimerDisabled = true }
        let r = try await LlamaEngine.shared.generate(messages: messages, maxTokens: maxTokens, temperature: temperature, stop: stop) { piece in
            self.reply(id, ["kind": "delta", "text": piece])
        }
        // A retry may have moved part of the model to the CPU: say so, and clear the old error.
        let share = LlamaEngine.shared.gpuShare
        update { $0.error = nil; $0.text = share.map { "Ready (\($0))" } ?? "Ready" }
        reply(id, ["kind": "done", "text": r.text, "finish": r.finish, "model": model,
                   "usage": ["prompt_tokens": r.promptTokens, "completion_tokens": r.completionTokens,
                             "total_tokens": r.promptTokens + r.completionTokens]])
    }
}
