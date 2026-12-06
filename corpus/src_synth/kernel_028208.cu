// task: Compute natural log of half power spectrum
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define PI 3.141592653589793f

__device__ float safe_log(float x) {
    return (x > 0.f) ? logf(x) : -logf(-x);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(size)) return;

    float half_power_spectrum = 0.5f * input[index];
    output[index] = safe_log(half_power_spectrum); // Remove __syncthreads()
}
