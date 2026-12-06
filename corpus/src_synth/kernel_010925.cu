// task: Pre-process market data for stress tests (float, apply factor shocks, in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ void apply_shock(float& value, float factor) {
    value *= factor;
}

extern "C" __global__ void kernel_entry(float* data, int size, float factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        apply_shock(data[idx], factor); // Removed syncthreads() here
    }
}
