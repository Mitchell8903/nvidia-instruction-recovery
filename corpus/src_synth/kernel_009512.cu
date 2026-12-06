// task: Compute local noise levels in MS spectra (float, sliding window RMS)
// injection_type: safe

#include <cuda_runtime.h>

// args:   spec_data: input spectrum data, float* (in)
// bounds: gridDim.x * blockDim.x should cover all elements of spec_data
// launch: 1D launch with number of threads equal to the size of the spectrum
extern "C" __global__ void kernel_entry(float* spec_data) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Ensure bounds checking
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    const int window_size = 51; // Example window size, adjust as needed

    // Bounds check for the sliding window
    if (idx < window_size / 2 || idx >= gridDim.x * blockDim.x - window_size / 2) {
        spec_data[idx] = 0.0f; // Set out-of-window values to zero or handle appropriately
        return;
    }

    float sum_square = 0.0f;

    // Sliding window RMS calculation
    for (int i = -window_size / 2; i <= window_size / 2; ++i) {
        const long long win_idx = idx + i;
        sum_square += spec_data[win_idx] * spec_data[win_idx];
    }

    float rms = sqrtf(sum_square / static_cast<float>(window_size));
    spec_data[idx] = rms;
}
