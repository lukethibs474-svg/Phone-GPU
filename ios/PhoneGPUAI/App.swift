import SwiftUI

@main
struct PhoneGPUAIApp: App {
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            ContentView()
                .onAppear { Link.shared.start() }
                .onOpenURL { url in
                    // phonegpu://connect?host=172.20.10.2
                    if let host = URLComponents(url: url, resolvingAgainstBaseURL: false)?
                        .queryItems?.first(where: { $0.name == "host" })?.value {
                        Link.shared.connect(to: host)
                    }
                }
        }
        .onChange(of: phase) { _, p in
            if p == .active { Link.shared.start() }
        }
    }
}

struct ContentView: View {
    @ObservedObject private var link = Link.shared
    @ObservedObject private var ai = AIService.shared
    @State private var typedHost = ""

    var body: some View {
        NavigationStack {
            List {
                Section {
                    HStack(spacing: 10) {
                        Circle().fill(link.connected ? Color.green : Color.orange).frame(width: 10, height: 10)
                        Text(link.status).font(.subheadline)
                    }
                    HStack {
                        TextField("Laptop address, e.g. 172.20.10.2", text: $typedHost)
                            .keyboardType(.numbersAndPunctuation)
                            .autocorrectionDisabled()
                            .textInputAutocapitalization(.never)
                        Button("Connect") {
                            let h = typedHost.trimmingCharacters(in: .whitespaces)
                            if !h.isEmpty { link.connect(to: h) }
                        }
                    }
                } header: { Text("Laptop") }

                Section {
                    if let m = ai.state.model {
                        Label("Loaded: \(m)", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
                    } else {
                        Text("No model loaded. Pick one in the PhoneGPU app on the laptop (AI chat tab).")
                            .foregroundStyle(.secondary)
                    }
                    if ai.state.loading || ai.state.downloading {
                        ProgressView(value: ai.state.progress)
                        Text(ai.state.text).font(.footnote).foregroundStyle(.secondary)
                        if ai.state.downloading {
                            Button("Stop download (the finished part is kept)") { ModelStore.shared.cancel() }
                                .font(.footnote)
                        }
                    }
                    if let e = ai.state.error, !(ai.state.loading || ai.state.downloading) {
                        Text(e).font(.footnote).foregroundStyle(.red)
                    }
                    if let c = ai.state.crashed {
                        Text("\(c) needed more memory than iOS gave the app last time. Pick a smaller model.")
                            .font(.footnote).foregroundStyle(.orange)
                    }
                    LabeledContent("Memory this app may use", value: fmt(Int64(LlamaEngine.availableMemory)))
                    LabeledContent("Free storage", value: fmt(ModelStore.shared.freeSpace))
                } header: { Text("AI model") }

                Section {
                    Text("Keep this app open while you use the AI: iOS pauses apps in the background. The screen stays on while it works.")
                    Text("Over the USB cable (Personal Hotspot on) is fastest. Downloads continue where they stopped if anything drops out.")
                } header: { Text("Tips") }
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            .navigationTitle("PhoneGPU AI")
        }
        .onAppear { typedHost = link.host }
    }
}
