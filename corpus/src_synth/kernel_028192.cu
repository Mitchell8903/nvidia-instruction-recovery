// task: Batched complex magnitude computation for float FFT results
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 256

__device__ float compute_magnitude(float real, float imag) {
    return sqrtf(real * real + imag * imag);
}

extern "C" __global__ void kernel_entry(const float* real_part, const float* imag_part, float* magnitudes, int batch_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        magnitudes[idx] = compute_magnitude(real_part[idx], imag_part[idx]); // Removed __syncthreads()
    }
}
