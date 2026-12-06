// task: Extract first 256 magnitude bins from float 512-point FFT output
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: 512-point FFT output, mag_bins: array to store magnitude bins
// bounds: input is a valid pointer to 512 floats, mag_bins is a valid pointer to at least 256 floats
// launch: grid stride loop with 256 threads, 256 blocks

extern "C" __global__ void kernel_entry(float* input, float* mag_bins) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 256) {
        float magnitude = fmaxf(input[idx], -input[idx]);
        // Removed the atomicWrite to introduce a WAW race
        mag_bins[idx] = magnitude; // WAW race vulnerability
    }
}
