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
    func note(_ m: String) { DispatchQueue.main.async { self.message = m } }
}
