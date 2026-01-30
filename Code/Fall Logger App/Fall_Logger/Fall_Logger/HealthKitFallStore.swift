import Foundation
import HealthKit
import Combine   // optional in newer Swift, but safe to include
import SwiftUI

final class HealthKitFallStore: ObservableObject {
    private let healthStore = HKHealthStore()

    @Published var authorizationStatus: String = "Not requested"
    @Published var samples: [HKQuantitySample] = []
    @Published var errorMessage: String?
    // Countdown in seconds when scheduling a delayed local add.
    // nil means no countdown active.
    @Published var countdown: Int?

    private var fallsType: HKQuantityType? {
        HKObjectType.quantityType(forIdentifier: .numberOfTimesFallen)
    }

    private var countdownTimer: Timer?

    func requestAuthorization() {
        guard HKHealthStore.isHealthDataAvailable() else {
            authorizationStatus = "Health data not available on this device"
            return
        }
        guard let fallsType else {
            authorizationStatus = "Falls type not available"
            return
        }

        // Read-only authorization: do not request share/write permissions.
        healthStore.requestAuthorization(toShare: [], read: [fallsType]) { [weak self] success, error in
            DispatchQueue.main.async {
                if let error {
                    self?.authorizationStatus = "Failed"
                    self?.errorMessage = error.localizedDescription
                    return
                }
                self?.authorizationStatus = success ? "Granted (read-only)" : "Denied"
            }
        }
    }

    /// Fetches discrete samples for "numberOfTimesFallen".
    /// Each sample is typically a count value (often 1) at a timestamp.
    func fetchFallSamples(limit: Int = 200) {
        guard let fallsType else {
            self.errorMessage = "Falls type not available"
            return
        }

        let sort = NSSortDescriptor(key: HKSampleSortIdentifierStartDate, ascending: false)

        let query = HKSampleQuery(
            sampleType: fallsType,
            predicate: nil,
            limit: limit,
            sortDescriptors: [sort]
        ) { [weak self] _, samples, error in
            DispatchQueue.main.async {
                if let error {
                    self?.errorMessage = error.localizedDescription
                    self?.samples = []
                    return
                }
                self?.samples = (samples as? [HKQuantitySample]) ?? []
            }
        }

        healthStore.execute(query)
    }

    func csvExport() -> String {
        // ISO 8601 for easy export
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]

        var csv = "timestamp,value\n"
        for s in samples {
            let ts = formatter.string(from: s.startDate)
            let v = s.quantity.doubleValue(for: .count())
            csv += "\(ts),\(v)\n"
        }
        return csv
    }
    
    func createCSVFile() throws -> URL {
        let csvString = csvExport()

        let filename = "fall_log_\(Int(Date().timeIntervalSince1970)).csv"
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(filename)

        try csvString.write(to: url, atomically: true, encoding: .utf8)
        return url
    }
    
    // MARK: - Local-only removal (does not modify Apple Health)
    /// Removes the specified sample from the in-memory list only.
    func removeFromList(sample: HKQuantitySample) {
        samples.removeAll { $0.uuid == sample.uuid }
    }
    
    /// Convenience for SwiftUI List.onDelete - local removal only.
    func removeFromList(at offsets: IndexSet) {
        samples.remove(atOffsets: offsets)
    }
    
    // MARK: - Local-only add (does not write to Apple Health)
    /// Appends a local-only fall sample (count = 1) at the given date.
    /// This is in-memory only and will not be persisted or written to HealthKit.
    func addLocalFall(date: Date = Date()) {
        guard let quantityType = fallsType else {
            self.errorMessage = "Cannot create local fall: Falls type not available on this device."
            return
        }
        
        let quantity = HKQuantity(unit: .count(), doubleValue: 1)
        let metadata: [String: Any] = [
            HKMetadataKeyWasUserEntered: true,
            "LocalOnly": true
        ]
        let sample = HKQuantitySample(
            type: quantityType,
            quantity: quantity,
            start: date,
            end: date,
            metadata: metadata
        )
        // Insert at the top so it appears first in descending date lists.
        samples.insert(sample, at: 0)
    }

    // MARK: - Delayed add with countdown
    /// Starts a 3-second countdown, then adds a local fall.
    /// If a countdown is already running, this does nothing.
    func startDelayedLocalFall(seconds: Int = 3) {
        // Prevent overlapping countdowns
        guard countdown == nil else { return }
        // Ensure we can create the sample at the end
        guard fallsType != nil else {
            self.errorMessage = "Cannot schedule local fall: Falls type not available on this device."
            return
        }

        countdown = seconds
        countdownTimer?.invalidate()
        countdownTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] t in
            guard let self = self else { return }
            DispatchQueue.main.async {
                if let remaining = self.countdown, remaining > 1 {
                    self.countdown = remaining - 1
                } else {
                    // Final tick: add the sample and end countdown
                    t.invalidate()
                    self.countdownTimer = nil
                    self.countdown = nil
                    self.addLocalFall()
                }
            }
        }
        // Ensure timer continues during run loop common modes (e.g., scrolling)
        RunLoop.main.add(countdownTimer!, forMode: .common)
    }

    deinit {
        countdownTimer?.invalidate()
    }
}

