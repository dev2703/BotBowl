import AVFoundation
import CoreImage
import Foundation

// Stream JPEG packets with capture time on the macOS monotonic host clock.
final class Capture: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let context = CIContext(options: [.cacheIntermediates: false])
    let space = CGColorSpaceCreateDeviceRGB()
    var previous = -Double.infinity
    var sequence = 0
    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        let stamp = CMSampleBufferGetPresentationTimeStamp(sample).seconds
        sequence += 1
        guard stamp - previous >= 0.045, let frame = CMSampleBufferGetImageBuffer(sample) else { return }
        let image = CIImage(cvPixelBuffer: frame)
        guard let jpeg = context.jpegRepresentation(of: image, colorSpace: space, options: [:]) else { return }
        previous = stamp
        let header = "\(Int64(stamp * 1e9)) \(sequence) \(jpeg.count)\n"
        do {
            try FileHandle.standardOutput.write(contentsOf: Data(header.utf8))
            try FileHandle.standardOutput.write(contentsOf: jpeg)
        } catch { exit(0) }
    }
}
let id = CommandLine.arguments.last!
let devices = AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .video, position: .unspecified).devices
guard let device = devices.first(where: { $0.uniqueID == id }) else {
    FileHandle.standardError.write(Data("External camera \(id) unavailable\n".utf8))
    exit(1)
}
let session = AVCaptureSession()
if session.canSetSessionPreset(.hd1280x720) { session.sessionPreset = .hd1280x720 }
let input = try AVCaptureDeviceInput(device: device)
let output = AVCaptureVideoDataOutput()
let capture = Capture()
output.alwaysDiscardsLateVideoFrames = true
output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
output.setSampleBufferDelegate(capture, queue: DispatchQueue(label: "botbowl.camera"))
guard session.canAddInput(input) else { exit(2) }
session.addInput(input)
guard session.canAddOutput(output) else { exit(3) }
session.addOutput(output)
session.startRunning()
RunLoop.main.run()
