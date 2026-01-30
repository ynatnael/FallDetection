//
//  ContentView.swift
//  Fall_Logger
//
//  Created by Natnael Tekeste on 12/01/2026.
//


import SwiftUI
import HealthKit


struct ContentView: View {
    @State private var shareURL: URL?
    @StateObject private var store = HealthKitFallStore()
    @State private var showExport = false
    // Track the sample the user is attempting to remove locally
    @State private var pendingRemoval: HKQuantitySample?
    // For handling removals initiated via onDelete (multiple selection not supported here; we confirm one-by-one)
    @State private var pendingRemovalFromIndex: Int?
    

    var body: some View {
        NavigationView {
            VStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 6) {
                    Text("HealthKit authorization: \(store.authorizationStatus)")
                        .font(.headline)

                    if let err = store.errorMessage {
                        Text("Error: \(err)")
                            .foregroundColor(.red)
                            .font(.subheadline)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal)

                HStack(spacing: 12) {
                    Button("Request Access") {
                        store.requestAuthorization()
                    }
                    .buttonStyle(.borderedProminent)

                    Button("Fetch Samples") {
                        store.fetchFallSamples()
                    }
                    .buttonStyle(.bordered)
                }

                HStack(spacing: 12) {
                    Button {
                        store.startDelayedLocalFall(seconds: 3)
                    } label: {
                        if let remaining = store.countdown {
                            Label("Adding in \(remaining)…", systemImage: "hourglass")
                        } else {
                            Label("Add Fall in 3s", systemImage: "plus.circle.fill")
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    // Prevent re-triggering while countdown is active
                    .disabled(store.countdown != nil)

                    Button("Export CSV") {
                        do {
                            shareURL = try store.createCSVFile()
                        } catch {
                            print("Failed to create CSV:", error)
                        }
                    }
                    .buttonStyle(.bordered)
                    .disabled(store.samples.isEmpty)
                    .sheet(isPresented: .constant(shareURL != nil), onDismiss: {
                        // Clear after dismissal so next export can present again
                        shareURL = nil
                    }) {
                        if let url = shareURL {
                            ShareSheet(items: [url])
                        } else {
                            // Fallback view if somehow nil
                            Text("Nothing to share")
                        }
                    }
                }

                if let remaining = store.countdown {
                    Text("Logging fall in \(remaining) seconds…")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                }

                List {
                    Section(header: Text("numberOfTimesFallen samples (\(store.samples.count))")) {
                        ForEach(store.samples, id: \.uuid) { s in
                            let value = s.quantity.doubleValue(for: .count())
                            VStack(alignment: .leading, spacing: 4) {
                                Text("Count: \(value, specifier: "%.0f")")
                                    .font(.headline)
                                Text("Start: \(s.startDate.formatted(date: .abbreviated, time: .standard))")
                                    .font(.subheadline)
                                if s.endDate != s.startDate {
                                    Text("End: \(s.endDate.formatted(date: .abbreviated, time: .standard))")
                                        .font(.subheadline)
                                }
                                if let wasUserEntered = s.metadata?[HKMetadataKeyWasUserEntered] as? Bool, wasUserEntered {
                                    Text("Local entry")
                                        .font(.caption)
                                        .foregroundColor(.secondary)
                                }
                            }
                            .swipeActions(edge: .trailing, allowsFullSwipe: false) {
                                Button(role: .destructive) {
                                    // Confirm local removal instead of deleting from Health
                                    pendingRemoval = s
                                } label: {
                                    Label("Remove", systemImage: "trash")
                                }
                            }
                        }
                        .onDelete { offsets in
                            // If user uses edit mode deletion, confirm the first selected index
                            guard let first = offsets.first,
                                  store.samples.indices.contains(first) else { return }
                            pendingRemovalFromIndex = first
                            pendingRemoval = store.samples[first]
                        }
                    }
                }
            }
            .navigationTitle("Fall Log Test")
            .sheet(isPresented: $showExport) {
                ExportView(csv: store.csvExport())
            }
            .confirmationDialog(
                "Remove this fall from the list?",
                isPresented: .constant(pendingRemoval != nil),
                titleVisibility: .visible
            ) {
                Button("Remove", role: .destructive) {
                    if let sample = pendingRemoval {
                        // Local-only removal
                        store.removeFromList(sample: sample)
                    }
                    // Clear pending state
                    pendingRemoval = nil
                    pendingRemovalFromIndex = nil
                }
                Button("Cancel", role: .cancel) {
                    pendingRemoval = nil
                    pendingRemovalFromIndex = nil
                }
            } message: {
                if let sample = pendingRemoval {
                    let count = sample.quantity.doubleValue(for: .count())
                    Text("This will remove the fall (count \(Int(count))) from the app's list. It will not change Apple Health.")
                } else {
                    Text("This will remove the selected fall from the app's list only. It will not change Apple Health.")
                }
            }
        }
    }
}

private struct ExportView: View {
    let csv: String
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationView {
            ScrollView {
                Text(csv)
                    .font(.system(.footnote, design: .monospaced))
                    .padding()
                    .textSelection(.enabled)
            }
            .navigationTitle("CSV Export")
            .toolbar {
                Button("Done") { dismiss() }
            }
        }
    }
}

