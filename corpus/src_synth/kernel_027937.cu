// task: Compute spectral flatness measure for `float` audio frame
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   audio_frame: input array of float audio samples
// bounds: audio_frame size must be a multiple of blockDim.x
// launch: gridDim.x * blockDim.x must equal audio_frame size

__device__ float compute_mean(float* frame, int n) {
    float sum = 0.0f;
    for (int i = 0; i <= n; ++i) { // Change this line to introduce the out-of-bounds read
        sum += frame[i];
    }
    return sum / n;
}

__device__ float compute_variance(float* frame, float mean, int n) {
    float var = 0.0f;
    for (int i = 0; i < n; ++i) {
        float diff = frame[i] - mean;
        var += diff * diff;
    }
    return var / n;
}

__device__ float compute_geometric_mean(float* frame, int n) {
    float prod = 1.0f;
    for (int i = 0; i < n; ++i) {
        prod *= frame[i];
    }
    return pow(prod, 1.0f / n);
}

extern "C" __global__ void kernel_entry(float* audio_frame, float* output_flatness, int num_samples) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    float mean = compute_mean(&audio_frame[idx], 1);
    float var = compute_variance(&audio_frame[idx], mean, 1);
    float geometric_mean = compute_geometric_mean(&audio_frame[idx], 1);

    output_flatness[idx] = pow(var / geometric_mean, -1.0f);
}
