//
//  ContentView.swift
//  Watch App Watch App
//
//  Created by Natnael Tekeste on 12/01/2026.
//

import SwiftUI

struct ContentView: View {
    var body: some View {
        VStack(spacing: 8) {
            Text("FallLogTest")
                .font(.headline)
            Text("Use the iPhone app to read HealthKit falls.")
                .font(.footnote)
                .multilineTextAlignment(.center)
        }
        .padding()
    }
}
