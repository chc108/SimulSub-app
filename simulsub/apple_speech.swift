// Apple SpeechAnalyzer（macOS 26+）串流語音辨識 helper：
// 從 stdin 讀取 16kHz Int16 單聲道 PCM，即時輸出 {"kind": "interim"|"final", "text": "..."} JSON 行。
@preconcurrency import AVFoundation
import CoreMedia
import Foundation
import Speech

@main
struct AppleSpeechHelper {
    static func main() async {
        let localeId = CommandLine.arguments.dropFirst().first ?? "ja-JP"
        let requested = Locale(identifier: localeId)

        guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: requested) else {
            fputs("Unsupported locale: \(localeId)\n", stderr)
            exit(2)
        }

        let transcriber = SpeechTranscriber(
            locale: locale,
            preset: .progressiveTranscription
        )

        let installed = await SpeechTranscriber.installedLocales
        if !installed.contains(where: { $0.identifier(.bcp47) == locale.identifier(.bcp47) }) {
            if let req = try? await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
                fputs("[AppleSpeech] Downloading model for \(locale.identifier)...\n", stderr)
                try? await req.downloadAndInstall()
            }
        }

        let analyzer = SpeechAnalyzer(modules: [transcriber])
        guard let analyzerFormat = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber]) else {
            fputs("No compatible audio format\n", stderr)
            exit(3)
        }

        guard let inputFormat = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true),
              let converter = AVAudioConverter(from: inputFormat, to: analyzerFormat) else {
            fputs("Failed to create AVAudioConverter\n", stderr)
            exit(4)
        }

        let (inputSequence, inputBuilder) = AsyncStream<AnalyzerInput>.makeStream()

        let resultTask = Task {
            do {
                for try await result in transcriber.results {
                    let text = String(result.text.characters)
                    let kind = result.isFinal ? "final" : "interim"
                    if let data = try? JSONSerialization.data(withJSONObject: ["kind": kind, "text": text]),
                       let line = String(data: data, encoding: .utf8) {
                        print(line)
                        fflush(stdout)
                    }
                }
            } catch {
                fputs("[AppleSpeech] results error: \(error)\n", stderr)
            }
        }

        do {
            try await analyzer.start(inputSequence: inputSequence)
        } catch {
            fputs("[AppleSpeech] start error: \(error)\n", stderr)
            exit(5)
        }

        // 每塊 100ms（16kHz Int16 = 3200 bytes）
        let feedTask = Task.detached {
            let chunkBytes = 3200
            var leftover = Data()
            var totalSamples: Int64 = 0
            var lastFinalizeSample: Int64 = 0
            var silentBlocks = 0
            var hasSpeechSinceFinalize = false
            var lastFinalizeTask: Task<Void, Never>?

            while true {
                let chunk = FileHandle.standardInput.readData(ofLength: chunkBytes)
                if chunk.isEmpty { break }
                leftover.append(chunk)
                let aligned = leftover.count - (leftover.count % 2)
                if aligned == 0 { continue }
                let useData = leftover.prefix(aligned)
                leftover = Data(leftover.dropFirst(aligned))

                let frameCount = AVAudioFrameCount(useData.count / 2)
                guard let inBuf = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: frameCount) else { continue }
                inBuf.frameLength = frameCount

                var sumSq: Double = 0
                useData.withUnsafeBytes { raw in
                    if let src = raw.bindMemory(to: Int16.self).baseAddress,
                       let dst = inBuf.int16ChannelData?[0] {
                        for i in 0..<Int(frameCount) {
                            let s = src[i]
                            dst[i] = s
                            let f = Double(s) / 32768.0
                            sumSq += f * f
                        }
                    }
                }
                let rms = sqrt(sumSq / Double(max(1, Int(frameCount))))
                if rms >= 0.01 {
                    hasSpeechSinceFinalize = true
                    silentBlocks = 0
                } else {
                    silentBlocks += 1
                }

                let ratio = analyzerFormat.sampleRate / inputFormat.sampleRate
                let outCap = AVAudioFrameCount(Double(frameCount) * ratio) + 16
                guard let outBuf = AVAudioPCMBuffer(pcmFormat: analyzerFormat, frameCapacity: outCap) else { continue }

                var consumed = false
                var convErr: NSError?
                converter.convert(to: outBuf, error: &convErr) { _, outStatus in
                    if consumed {
                        outStatus.pointee = .noDataNow
                        return nil
                    }
                    consumed = true
                    outStatus.pointee = .haveData
                    return inBuf
                }
                if convErr == nil && outBuf.frameLength > 0 {
                    inputBuilder.yield(AnalyzerInput(buffer: outBuf))
                    totalSamples += Int64(frameCount)
                }

                // 講過話後停頓 >= 0.4s（4 塊）或單句達 8s（128000 samples）時依序切段定稿
                let elapsedSamples = totalSamples - lastFinalizeSample
                if hasSpeechSinceFinalize && (silentBlocks >= 4 || elapsedSamples >= 128000) {
                    let through = CMTime(value: max(0, totalSamples - 1600), timescale: 16000)
                    lastFinalizeSample = totalSamples
                    hasSpeechSinceFinalize = false
                    silentBlocks = 0
                    let prev = lastFinalizeTask
                    lastFinalizeTask = Task {
                        await prev?.value
                        try? await analyzer.finalize(through: through)
                    }
                }
            }
            await lastFinalizeTask?.value
            inputBuilder.finish()
        }

        await feedTask.value
        try? await analyzer.finalizeAndFinishThroughEndOfInput()
        _ = await resultTask.result
    }
}
