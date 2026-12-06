// task: Complex float 1D Spherical Harmonics Decomposition for acoustics
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input complex float array, [n_samples]
// bounds: n_samples is a positive integer
// launch: grid size of (1), block size of (256)
extern "C" __global__ void kernel_entry(float* in_data, int n_samples) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    // Example operation: compute the magnitude of each complex number
    float real_part = in_data[idx];
    float imag_part = in_data[idx + n_samples];
    float magnitude = sqrtf(real_part * real_part + imag_part * imag_part);

    // Store the result back to global memory without synchronization
    in_data[idx] = magnitude;
}
