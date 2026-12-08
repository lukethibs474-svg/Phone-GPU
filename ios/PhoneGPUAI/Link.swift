// The connection to PhoneGPU on the laptop: a WebSocket to its phone port (8443), the same one
// the Safari page uses. The app says it is the native app, so the laptop sends it AI work only.
// It finds the laptop by itself: the last address that worked, then every address on the USB
// cable's network and the Wi-Fi network.

import Foundation
import UIKit

final class Link: NSObject, ObservableObject, URLSessionWebSocketDelegate {
    static let shared = Link()
    static let port = 8443

    @Published var status = "Looking for your laptop…"
    @Published var connected = false
    @Published var host: String = UserDefaults.standard.string(forKey: "laptopHost") ?? ""

    private var session: URLSession!
    private var socket: URLSessionWebSocketTask?
    private var connecting = false
    private var currentHost: String?
    private var workerId: Int?
    private let sendQueue = DispatchQueue(label: "phonegpu.link.send")

    override init() {
        super.init()
        let q = OperationQueue()
        q.maxConcurrentOperationCount = 1
        session = URLSession(configuration: .default, delegate: self, delegateQueue: q)
    }

    var laptopHost: String? { currentHost }

    func start() {
        guard !connecting, socket == nil else { return }
        connecting = true
        Task { await findAndConnect() }
    }

    /// Connect to an address the user typed (or the last one), else search.
    func connect(to host: String) {
        UserDefaults.standard.set(host, forKey: "laptopHost")
        DispatchQueue.main.async { self.host = host }
        socket?.cancel(with: .goingAway, reason: nil)
        socket = nil
        connecting = false
        start()
    }

    private func set(_ text: String, connected: Bool? = nil) {
        DispatchQueue.main.async {
            self.status = text
            if let connected { self.connected = connected }
        }
    }

    private func findAndConnect() async {
        while true {
            set("Looking for your laptop…", connected: false)
            var candidates: [String] = []
            if let saved = UserDefaults.standard.string(forKey: "laptopHost"), !saved.isEmpty { candidates.append(saved) }
            var found = await firstAnswering(candidates)
            if found == nil { found = await firstAnswering(Network.nearbyHosts()) }
            if let h = found {
                open(h)
                return
            }
            set("Can't find PhoneGPU on the laptop. Turn it on, plug the iPhone in with Personal Hotspot on (or use the same Wi-Fi), or type the laptop's address below.")
            try? await Task.sleep(nanoseconds: 4_000_000_000)
        }
    }

    /// The first host that answers PhoneGPU's /trust check, trying many at once.
    private func firstAnswering(_ hosts: [String]) async -> String? {
        if hosts.isEmpty { return nil }
        return await withTaskGroup(of: String?.self) { group in
            var next = 0
            var running = 0
            while next < hosts.count && running < 32 {
                let h = hosts[next]
                next += 1
                running += 1
                group.addTask { await Probe.isPhoneGPU(h) ? h : nil }
            }
            while running > 0 {
                let r = await group.next() ?? nil
                running -= 1
                if let r { group.cancelAll(); return r }
                if next < hosts.count {
                    let h = hosts[next]
                    next += 1
                    running += 1
                    group.addTask { await Probe.isPhoneGPU(h) ? h : nil }
                }
            }
            return nil
        }
    }

    private func open(_ host: String) {
        currentHost = host
        UserDefaults.standard.set(host, forKey: "laptopHost")
        DispatchQueue.main.async { self.host = host }
        set("Connecting to \(host)…")
        let url = URL(string: "wss://\(host):\(Link.port)/ws")!
        let ws = session.webSocketTask(with: url)
        ws.maximumMessageSize = 64 << 20
        socket = ws
        ws.resume()
        receive(ws)
    }

    func urlSession(_ session: URLSession, webSocketTask: URLSessionWebSocketTask, didOpenWithProtocol protocol: String?) {
        connecting = false
        let device = UIDevice.current
        let info: [String: Any] = [
            "native": true,
            "ua": "PhoneGPU-App (iPhone; iOS \(device.systemVersion))",
            "touch": 5,
            "app": Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "1",
            "memoryMB": Int(ProcessInfo.processInfo.physicalMemory / 1_048_576),
            "availableMB": Int(LlamaEngine.availableMemory / 1_048_576),
        ]
        send(["type": "hello", "info": info])
        set("Connected to \(currentHost ?? "the laptop")", connected: true)
        AIService.shared.sendState()
    }

    func urlSession(_ session: URLSession, webSocketTask: URLSessionWebSocketTask,
                    didCloseWith closeCode: URLSessionWebSocketTask.CloseCode, reason: Data?) {
        dropped()
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if task === socket { dropped() }
    }

    func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        acceptLaptop(challenge, laptopHost: currentHost, completionHandler)
    }

    private func dropped() {
        guard socket != nil || connecting else { return }
        socket = nil
        connecting = false
        set("Lost the laptop; reconnecting…", connected: false)
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { self.start() }
    }

    private func receive(_ ws: URLSessionWebSocketTask) {
        ws.receive { [weak self] result in
            guard let self, ws === self.socket else { return }
            switch result {
            case .failure:
                self.dropped()
            case .success(let msg):
                if case .string(let text) = msg,
                   let data = text.data(using: .utf8),
                   let m = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                    self.handle(m)
                }
                self.receive(ws)
            }
        }
    }

    private func handle(_ m: [String: Any]) {
        switch m["type"] as? String {
        case "ping":
            send(["type": "pong", "t": m["t"] ?? 0])
        case "welcome":
            workerId = m["id"] as? Int
        case "gameStats":
            if let st = m["stats"] as? [String: Any] { GameStatus.shared.update(st) }
        case "aiLoad", "aiDownload", "aiCatalog", "aiDelete", "chat", "aiStop", "aiUnload":
            AIService.shared.handle(m)
        default:
            break
        }
    }

    func send(_ obj: [String: Any]) {
        guard let ws = socket,
              let data = try? JSONSerialization.data(withJSONObject: obj),
              let text = String(data: data, encoding: .utf8) else { return }
        sendQueue.async { ws.send(.string(text)) { _ in } }
    }
}

/// Is PhoneGPU listening at this address? (its /trust page answers {"trusted":true})
enum Probe {
    final class Accept: NSObject, URLSessionDelegate {
        let host: String
        init(_ host: String) { self.host = host }
        func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
            acceptLaptop(challenge, laptopHost: host, completionHandler)
        }
    }

    static func isPhoneGPU(_ host: String) async -> Bool {
        guard let url = URL(string: "https://\(host):\(Link.port)/trust") else { return false }
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 2
        config.timeoutIntervalForResource = 3
        let s = URLSession(configuration: config, delegate: Accept(host), delegateQueue: nil)
        defer { s.invalidateAndCancel() }
        guard let r = try? await s.data(from: url), (r.1 as? HTTPURLResponse)?.statusCode == 200 else { return false }
        return String(data: r.0, encoding: .utf8)?.contains("trusted") == true
    }
}

/// Addresses that could be the laptop: the rest of each local IPv4 network the phone is on
/// (Personal Hotspot over the cable is 172.20.10.x; Wi-Fi is usually a /24).
enum Network {
    static func nearbyHosts() -> [String] {
        var out: [String] = []
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let first = ifaddr else { return out }
        defer { freeifaddrs(ifaddr) }
        var nets: [(name: String, ip: UInt32, mask: UInt32)] = []
        for p in sequence(first: first, next: { $0.pointee.ifa_next }) {
            let a = p.pointee
            guard let addr = a.ifa_addr, addr.pointee.sa_family == UInt8(AF_INET), let maskp = a.ifa_netmask else { continue }
            let name = String(cString: a.ifa_name)
            guard name.hasPrefix("bridge") || name.hasPrefix("en") || name.hasPrefix("ap") else { continue }
            let ip = addr.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { UInt32(bigEndian: $0.pointee.sin_addr.s_addr) }
            let mask = maskp.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { UInt32(bigEndian: $0.pointee.sin_addr.s_addr) }
            if ip >> 24 == 127 || ip >> 16 == 0xA9FE { continue }
            nets.append((name, ip, mask))
        }
        // The cable first: it is the fast link.
        nets.sort { ($0.name.hasPrefix("bridge") ? 0 : 1) < ($1.name.hasPrefix("bridge") ? 0 : 1) }
        for n in nets {
            let mask = max(n.mask, 0xFFFF_FF00) // at most 254 addresses per network
            let base = n.ip & mask
            let count = ~mask
            guard count > 1 else { continue }
            for i in 1..<count {
                let h = base | i
                if h == n.ip { continue }
                out.append("\(h >> 24).\((h >> 16) & 255).\((h >> 8) & 255).\(h & 255)")
            }
        }
        return out
    }
}
