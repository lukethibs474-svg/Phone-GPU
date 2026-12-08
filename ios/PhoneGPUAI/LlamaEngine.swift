// Runs a GGUF chat model with llama.cpp on the iPhone's GPU (Metal).
// Every llama.cpp call happens on one serial queue: the library is not thread-safe per context.

import Foundation
import Metal
import llama
import os

struct AIError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

/// llama.cpp could not run the model on the GPU (usually: iOS gave the app no more GPU memory).
struct GpuFull: Error { let code: Int32; let detail: String }

struct ChatMessage {
    let role: String
    let content: String
}

struct GenerateResult {
    var text = ""
    var promptTokens = 0
    var completionTokens = 0
    var finish = "stop"
}

private final class ProgressBox {
    let f: (Double) -> Void
    init(_ f: @escaping (Double) -> Void) { self.f = f }
}

final class LlamaEngine {
    static let shared = LlamaEngine()

    private let queue = DispatchQueue(label: "phonegpu.llama", qos: .userInitiated)
    private var model: OpaquePointer?
    private var ctx: OpaquePointer?
    private let stateLock = NSLock()
    private var _modelId: String?
    private var _stop = false
    // What is loaded, so it can be loaded again with fewer layers on the GPU.
    private var loadedPath: String?
    private var loadedContext = 4096
    private var gpuLayers: Int32 = 999
    private var layerCount: Int32 = 0
    /// How many layers run on the GPU (nil: all of them). Shown in the app.
    var gpuShare: String? {
        stateLock.lock(); defer { stateLock.unlock() }
        guard model != nil, layerCount > 0, gpuLayers < layerCount else { return nil }
        return gpuLayers == 0 ? "CPU only" : "\(gpuLayers) of \(layerCount) layers on the GPU"
    }

    var modelId: String? { stateLock.lock(); defer { stateLock.unlock() }; return _modelId }
    func requestStop() { stateLock.lock(); _stop = true; stateLock.unlock() }
    private var stopRequested: Bool { stateLock.lock(); defer { stateLock.unlock() }; return _stop }

    private init() {
        llama_backend_init()
        // Keep llama.cpp's own error lines: they say why something failed.
        llama_log_set({ level, text, _ in
            guard let text, level.rawValue >= GGML_LOG_LEVEL_WARN.rawValue else { return }
            LlamaEngine.noteLog(String(cString: text))
        }, nil)
    }

    private static let logLock = NSLock()
    private static var recentLog: [String] = []
    static func noteLog(_ line: String) {
        let l = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !l.isEmpty else { return }
        logLock.lock(); recentLog.append(l); if recentLog.count > 6 { recentLog.removeFirst() }; logLock.unlock()
    }
    private static func takeLog() -> String {
        logLock.lock(); defer { recentLog.removeAll(); logLock.unlock() }
        return recentLog.suffix(2).joined(separator: " / ")
    }

    /// What iOS lets one app keep on the GPU.
    static var gpuBudget: UInt64 { MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize ?? 0 }
    private static func savedLayersKey(_ id: String) -> String { "gpuLayers.\(id)" }

    /// Bytes this app may still allocate before iOS ends it.
    static var availableMemory: UInt64 { UInt64(os_proc_available_memory()) }

    func load(path: String, id: String, contextSize: Int, progress: @escaping (Double) -> Void) async throws {
        try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
            queue.async {
                // Start from what fit last time; a big model on its first load gets a share of the GPU
                // that fits iOS's limit for one app (weights + working space).
                var layers: Int32 = 999
                let saved = UserDefaults.standard.object(forKey: Self.savedLayersKey(id)) as? Int
                if let saved { layers = Int32(saved) }
                do {
                    try self.loadOnQueue(path: path, id: id, contextSize: contextSize, gpuLayers: layers, progress: progress)
                    if saved == nil, let f = try? FileManager.default.attributesOfItem(atPath: path)[.size] as? NSNumber,
                       Self.gpuBudget > 0 {
                        let room = Double(Self.gpuBudget) * 0.8 - 700e6 // working space and the KV cache
                        let size = f.doubleValue
                        if size > room, self.layerCount > 0 {
                            let fit = Int32(max(0, Double(self.layerCount) * room / size))
                            try self.loadOnQueue(path: path, id: id, contextSize: contextSize, gpuLayers: fit, progress: progress)
                        }
                    }
                    c.resume()
                } catch { c.resume(throwing: error) }
            }
        }
    }

    private func loadOnQueue(path: String, id: String, contextSize: Int, gpuLayers layers: Int32,
                             progress: @escaping (Double) -> Void) throws {
        unloadOnQueue()
        var mp = llama_model_default_params()
        mp.n_gpu_layers = layers
        let box = Unmanaged.passRetained(ProgressBox(progress))
        mp.progress_callback = { p, ud in
            if let ud { Unmanaged<ProgressBox>.fromOpaque(ud).takeUnretainedValue().f(Double(p)) }
            return true
        }
        mp.progress_callback_user_data = box.toOpaque()
        let m = llama_model_load_from_file(path, mp)
        box.release()
        guard let m else { throw AIError("could not read the model file (is it a GGUF chat model?)") }
        var cp = llama_context_default_params()
        cp.n_ctx = UInt32(contextSize)
        cp.n_batch = 512
        cp.n_ubatch = 256
        let threads = Int32(max(1, min(6, ProcessInfo.processInfo.activeProcessorCount - 2)))
        cp.n_threads = threads
        cp.n_threads_batch = threads
        guard let cx = llama_init_from_model(m, cp) else {
            llama_model_free(m)
            throw AIError("not enough memory for the model's working space; try a smaller model")
        }
        let n = llama_model_n_layer(m)
        stateLock.lock()
        model = m; ctx = cx; _modelId = id
        loadedPath = path; loadedContext = contextSize
        layerCount = n; gpuLayers = min(layers, n)
        stateLock.unlock()
    }

    /// The GPU ran out of room while answering: load the model again with fewer layers on the GPU
    /// (the rest run on the CPU), and remember that for next time. False when already on the CPU.
    private func shrinkGpuShare() -> Bool {
        guard let path = loadedPath, let id = modelId, gpuLayers > 0 else { return false }
        let next: Int32 = gpuLayers >= layerCount ? layerCount * 3 / 4 : gpuLayers > 8 ? gpuLayers * 2 / 3 : 0
        do {
            try loadOnQueue(path: path, id: id, contextSize: loadedContext, gpuLayers: next, progress: { _ in })
            UserDefaults.standard.set(Int(next), forKey: Self.savedLayersKey(id))
            return true
        } catch {
            return false
        }
    }

    func unload() async {
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            queue.async { self.unloadOnQueue(); c.resume() }
        }
    }

    private func unloadOnQueue() {
        if let ctx { llama_free(ctx) }
        if let model { llama_model_free(model) }
        stateLock.lock()
        ctx = nil
        model = nil
        _modelId = nil
        stateLock.unlock()
    }

    /// Answer a chat. `onText` gets each new piece of the answer (on the engine's queue).
    func generate(messages: [ChatMessage], maxTokens: Int, temperature: Double, stop: [String],
                  onText: @escaping (String) -> Void) async throws -> GenerateResult {
        stateLock.lock(); _stop = false; stateLock.unlock()
        return try await withCheckedThrowingContinuation { (c: CheckedContinuation<GenerateResult, Error>) in
            queue.async {
                var attempt = 0
                while true {
                    do {
                        c.resume(returning: try self.generateOnQueue(messages, maxTokens, temperature, stop, onText))
                        return
                    } catch let e as GpuFull {
                        // Nothing was said yet: try again with less of the model on the GPU.
                        attempt += 1
                        if attempt <= 4, self.shrinkGpuShare() { continue }
                        c.resume(throwing: AIError("the iPhone ran out of GPU memory for this model (code \(e.code)\(e.detail.isEmpty ? "" : ": " + e.detail)). Pick a smaller model."))
                        return
                    } catch {
                        c.resume(throwing: error)
                        return
                    }
                }
            }
        }
    }

    private func prompt(for messages: [ChatMessage], model: OpaquePointer) -> String {
        let tmpl = llama_model_chat_template(model, nil)
        var allocs: [UnsafeMutablePointer<CChar>] = []
        defer { allocs.forEach { free($0) } }
        var chat: [llama_chat_message] = []
        for m in messages {
            guard let r = strdup(m.role), let t = strdup(m.content) else { continue }
            allocs += [r, t]
            chat.append(llama_chat_message(role: r, content: t))
        }
        var cap = messages.reduce(0) { $0 + $1.content.utf8.count } * 2 + 2048
        var buf = [CChar](repeating: 0, count: cap)
        var n = llama_chat_apply_template(tmpl, chat, chat.count, true, &buf, Int32(cap))
        if n > Int32(cap) {
            cap = Int(n) + 1
            buf = [CChar](repeating: 0, count: cap)
            n = llama_chat_apply_template(tmpl, chat, chat.count, true, &buf, Int32(cap))
        }
        if n > 0 {
            let bytes = buf[0..<Int(n)].map { UInt8(bitPattern: $0) }
            return String(decoding: bytes, as: UTF8.self)
        }
        // A template llama.cpp doesn't know: ChatML, which most small models understand.
        return messages.map { "<|im_start|>\($0.role)\n\($0.content)<|im_end|>\n" }.joined() + "<|im_start|>assistant\n"
    }

    private func generateOnQueue(_ messages: [ChatMessage], _ maxTokens: Int, _ temperature: Double, _ stop: [String],
                                 _ onText: (String) -> Void) throws -> GenerateResult {
        guard let model, let ctx else { throw AIError("no model is loaded") }
        let vocab = llama_model_get_vocab(model)
        let text = prompt(for: messages, model: model)

        // Tokenize.
        let utf8Count = Int32(text.utf8.count)
        var tokens = [llama_token](repeating: 0, count: Int(utf8Count) + 16)
        var nTok = llama_tokenize(vocab, text, utf8Count, &tokens, Int32(tokens.count), true, true)
        if nTok < 0 {
            tokens = [llama_token](repeating: 0, count: Int(-nTok))
            nTok = llama_tokenize(vocab, text, utf8Count, &tokens, Int32(tokens.count), true, true)
        }
        guard nTok > 0 else { throw AIError("could not read the question") }
        tokens = Array(tokens[0..<Int(nTok)])

        let nCtx = Int(llama_n_ctx(ctx))
        let answerRoom = max(64, min(maxTokens, nCtx / 2))
        if tokens.count > nCtx - answerRoom {
            tokens = Array(tokens.suffix(nCtx - answerRoom)) // keep the newest part of the conversation
        }

        llama_memory_clear(llama_get_memory(ctx), true)
        var result = GenerateResult()
        result.promptTokens = tokens.count

        // Read the prompt in batches.
        var i = 0
        while i < tokens.count {
            if stopRequested { result.finish = "stop"; return result }
            let n = min(512, tokens.count - i)
            let rc = tokens.withUnsafeMutableBufferPointer { p in
                llama_decode(ctx, llama_batch_get_one(p.baseAddress! + i, Int32(n)))
            }
            if rc < 0 { throw GpuFull(code: rc, detail: Self.takeLog()) }
            if rc != 0 { throw AIError("the model could not read the question (code \(rc))") }
            i += n
        }

        let chain = llama_sampler_chain_init(llama_sampler_chain_default_params())
        defer { llama_sampler_free(chain) }
        if temperature <= 0.01 {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy())
        } else {
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95, 1))
            llama_sampler_chain_add(chain, llama_sampler_init_min_p(0.05, 1))
            llama_sampler_chain_add(chain, llama_sampler_init_temp(Float(temperature)))
            llama_sampler_chain_add(chain, llama_sampler_init_dist(UInt32.random(in: 0..<UInt32.max)))
        }

        var pending: [UInt8] = []
        var piece = [CChar](repeating: 0, count: 256)
        let limit = min(answerRoom, nCtx - tokens.count)
        result.finish = "length"
        for _ in 0..<limit {
            if stopRequested { result.finish = "stop"; break }
            var tok = llama_sampler_sample(chain, ctx, -1)
            if llama_vocab_is_eog(vocab, tok) { result.finish = "stop"; break }
            var len = llama_token_to_piece(vocab, tok, &piece, Int32(piece.count), 0, false)
            if len < 0 {
                piece = [CChar](repeating: 0, count: Int(-len) + 8)
                len = llama_token_to_piece(vocab, tok, &piece, Int32(piece.count), 0, false)
            }
            if len > 0 { pending += piece[0..<Int(len)].map { UInt8(bitPattern: $0) } }
            let out = takeValidUTF8(&pending)
            if !out.isEmpty {
                result.text += out
                if let s = stop.first(where: { !$0.isEmpty && result.text.hasSuffix($0) }) {
                    result.text.removeLast(s.count)
                    result.finish = "stop"
                    result.completionTokens += 1
                    break
                }
                onText(out)
            }
            result.completionTokens += 1
            let rc = llama_decode(ctx, llama_batch_get_one(&tok, 1))
            if rc != 0 { throw AIError("the model stopped unexpectedly (code \(rc))") }
        }
        if !pending.isEmpty {
            let rest = String(decoding: pending, as: UTF8.self)
            result.text += rest
            onText(rest)
        }
        return result
    }
}

/// The longest prefix of `bytes` that is whole UTF-8 characters; a character split across tokens
/// waits for the next piece.
private func takeValidUTF8(_ bytes: inout [UInt8]) -> String {
    if bytes.isEmpty { return "" }
    for cut in 0...min(3, bytes.count) {
        let end = bytes.count - cut
        if end == 0 { break }
        if let s = String(bytes: bytes[0..<end], encoding: .utf8) {
            bytes.removeFirst(end)
            return s
        }
    }
    if bytes.count > 8 {
        let s = String(decoding: bytes, as: UTF8.self)
        bytes.removeAll()
        return s
    }
    return ""
}
