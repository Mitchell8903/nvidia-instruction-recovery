// task: Fused STFT and spectral centroid calculation for float frames
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input audio data (float), out_freqs: output frequency bins (float), out_centroids: output centroids (float)
// bounds: gridDim.x * blockDim.x must be at least as large as the number of frames
// launch: threads_per_block should be a power of 2 for efficient memory access

extern "C" __global__ void kernel_entry(const float* in_data, float* out_freqs, float* out_centroids) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const int frame_size = 256; // Example frame size
    const int num_bins = 128;   // Example number of frequency bins

    float window[frame_size];
    for (int i = 0; i < frame_size; ++i) {
        window[i] = in_data[idx * frame_size + i];
    }

    float stft[num_bins];
    for (int k = 0; k < num_bins; ++k) {
        stft[k] = 0.0f;
        for (int n = 0; n < frame_size; ++n) {
            stft[k] += window[n] * cos(2.0f * M_PI * k * n / frame_size);
        }
    }

    float centroid = 0.0f;
    float sum_power = 0.0f;
    for (int k = 0; k < num_bins; ++k) {
        if (stft[k] > 0) {
            centroid += k * stft[k];
            sum_power += stft[k];
        }
    }

    out_freqs[idx] = centroid / sum_power;
    out_centroids[idx] = sum_power / frame_size; // Removed the atomicAdd, causing a WAW race
}
