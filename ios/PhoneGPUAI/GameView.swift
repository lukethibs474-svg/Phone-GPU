// Games: the app shows PhoneGPU's GPU page (the same WebGPU renderer Safari runs) in a web view,
// so one app does both jobs. Over Safari it adds: it opens and starts by itself, keeps the screen
// on, and when iOS ends the page for using too much memory it loads it again right away.

import SwiftUI
import WebKit

struct GameView: UIViewRepresentable {
    let host: String?

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        config.allowsInlineMediaPlayback = true
        config.mediaTypesRequiringUserActionForPlayback = []
        config.websiteDataStore = .default()
        let web = WKWebView(frame: .zero, configuration: config)
        web.navigationDelegate = context.coordinator
        web.isInspectable = true
        web.scrollView.contentInsetAdjustmentBehavior = .never
        web.backgroundColor = .black
        web.isOpaque = false
        context.coordinator.web = web
        return web
    }

    func updateUIView(_ web: WKWebView, context: Context) {
        context.coordinator.show(host)
    }

    final class Coordinator: NSObject, WKNavigationDelegate {
        weak var web: WKWebView?
        private var loadedHost: String?
        private var restarts = 0

        func pageURL(_ host: String) -> URL? { URL(string: "https://\(host):\(Link.port)/?autostart=1") }

        func show(_ host: String?) {
            guard let host, !host.isEmpty, host != loadedHost, let url = pageURL(host), let web else { return }
            loadedHost = host
            web.load(URLRequest(url: url))
        }

        // The laptop's own certificate: trusted for the laptop's address only.
        func webView(_ webView: WKWebView, didReceive challenge: URLAuthenticationChallenge,
                     completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
            acceptLaptop(challenge, laptopHost: loadedHost, completionHandler)
        }

        // iOS ended the page (usually memory): start it again so the game carries on.
        func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
            restarts += 1
            GameStatus.shared.note("The GPU page ran out of memory and was restarted (\(restarts)×).")
            if let h = loadedHost, let url = pageURL(h) {
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { webView.load(URLRequest(url: url)) }
            }
        }

        func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) { retry(webView) }
        func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) { retry(webView) }

        private func retry(_ webView: WKWebView) {
            guard let h = loadedHost, let url = pageURL(h) else { return }
            DispatchQueue.main.asyncAfter(deadline: .now() + 3) {
                if webView.url == nil || webView.isLoading == false { webView.load(URLRequest(url: url)) }
            }
        }
    }
}

final class GameStatus: ObservableObject {
    static let shared = GameStatus()
    @Published var message: String?
    /// Live numbers from the laptop (sent once a second while connected).
    @Published var active = false
    @Published var fps: Double = 0
    @Published var size: String?
    @Published var gpuBusy: Int?
    @Published var pingMs: Int?
    @Published var linkMBps: Double = 0
    @Published var lastUpdate = Date.distantPast

    func note(_ m: String) { DispatchQueue.main.async { self.message = m } }

    func update(_ s: [String: Any]) {
        let num = { (k: String) -> Double? in (s[k] as? NSNumber)?.doubleValue }
        DispatchQueue.main.async {
            self.active = (s["active"] as? Bool) ?? false
            self.fps = num("fps") ?? 0
            if let w = num("width"), let h = num("height") { self.size = "\(Int(w))×\(Int(h))" }
            self.gpuBusy = num("gpuBusy").map { Int($0) }
            self.pingMs = num("pingMs").map { Int($0) }
            self.linkMBps = num("linkMBps") ?? 0
            self.lastUpdate = Date()
        }
    }
}

/// The phone's own state: iOS reports heat as a level (it gives apps no temperature in degrees),
/// plus the battery.
final class PhoneHealth: ObservableObject {
    static let shared = PhoneHealth()
    @Published var thermal = ProcessInfo.processInfo.thermalState
    @Published var battery: Float = -1
    @Published var charging = false

    private init() {
        UIDevice.current.isBatteryMonitoringEnabled = true
        refresh()
        let nc = NotificationCenter.default
        nc.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: .main) { [weak self] _ in self?.refresh() }
        nc.addObserver(forName: UIDevice.batteryLevelDidChangeNotification, object: nil, queue: .main) { [weak self] _ in self?.refresh() }
        nc.addObserver(forName: UIDevice.batteryStateDidChangeNotification, object: nil, queue: .main) { [weak self] _ in self?.refresh() }
    }

    func refresh() {
        thermal = ProcessInfo.processInfo.thermalState
        battery = UIDevice.current.batteryLevel
        let st = UIDevice.current.batteryState
        charging = st == .charging || st == .full
        // The laptop's overlay shows the phone's heat too.
        Link.shared.send(["type": "stats", "stats": ["thermal": thermalName, "battery": battery, "charging": charging]])
    }

    var thermalName: String {
        switch thermal {
        case .nominal: return "Cool"
        case .fair: return "Warm"
        case .serious: return "Hot"
        case .critical: return "Too hot"
        @unknown default: return "?"
        }
    }
}

/// The stats bar under the game: frame rate, resolution, GPU load, heat, battery, link.
struct StatsBar: View {
    @ObservedObject private var g = GameStatus.shared
    @ObservedObject private var h = PhoneHealth.shared
    private let tick = Timer.publish(every: 5, on: .main, in: .common).autoconnect()

    var body: some View {
        let live = g.active && Date().timeIntervalSince(g.lastUpdate) < 5
        HStack(spacing: 14) {
            stat("FPS", live ? String(format: "%.0f", g.fps) : "–", color: fpsColor(live))
            if let s = g.size, live { stat("RES", s) }
            stat("GPU", g.gpuBusy.map { "\($0)%" } ?? "–", color: (g.gpuBusy ?? 0) > 90 ? .orange : .primary)
            stat("HEAT", h.thermalName, color: heatColor)
            if h.battery >= 0 {
                stat(h.charging ? "BATT ⚡" : "BATT", "\(Int(h.battery * 100))%",
                     color: h.battery < 0.2 && !h.charging ? .red : .primary)
            }
            if let p = g.pingMs { stat("PING", "\(p) ms") }
            if live { stat("LINK", String(format: "%.1f MB/s", g.linkMBps)) }
        }
        .font(.system(size: 13, weight: .semibold, design: .monospaced))
        .lineLimit(1)
        .minimumScaleFactor(0.6)
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .frame(maxWidth: .infinity)
        .background(.black.opacity(0.85))
        .foregroundStyle(.white)
        .onReceive(tick) { _ in h.refresh() }
    }

    private func stat(_ label: String, _ value: String, color: Color = .primary) -> some View {
        VStack(spacing: 1) {
            Text(label).font(.system(size: 9, weight: .bold)).foregroundStyle(.gray)
            Text(value).foregroundStyle(color == .primary ? .white : color)
        }
    }

    private func fpsColor(_ live: Bool) -> Color {
        guard live else { return .primary }
        return g.fps >= 50 ? .green : g.fps >= 30 ? .yellow : .orange
    }

    private var heatColor: Color {
        switch h.thermal {
        case .nominal: return .green
        case .fair: return .yellow
        case .serious: return .orange
        default: return .red
        }
    }
}
