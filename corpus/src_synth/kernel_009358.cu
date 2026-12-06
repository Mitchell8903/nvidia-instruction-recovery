// task: Call ChIP-seq peaks using a simple sliding window threshold.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   peaks: input peak data (float), num_peaks: number of peaks (int)
// bounds: 0 <= i < num_peaks, 0 <= j < width * height
// launch: blocks_per_grid = ceil(num_peaks / blockDim.x)

extern "C" __global__ void kernel_entry(float* peaks, int num_peaks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_peaks) return;

    float peak_value = peaks[idx];
    int window_size = 10; // Example window size
    int half_window = window_size / 2;

    for (int i = -half_window; i <= half_window; ++i) {
        int neighbor_idx = idx + i;
        if (neighbor_idx >= 0 && neighbor_idx < num_peaks) {
            float neighbor_value = peaks[neighbor_idx];
            if (neighbor_value > peak_value) {
                // Removed __syncthreads()
                peaks[idx] = neighbor_value;
                break;
            }
        }
    }
}
