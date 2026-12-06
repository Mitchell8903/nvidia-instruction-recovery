// task: Batched `float` audio copy using `cuda::memcpy_async` (cooperative groups)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* src, float* dst, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Copy element without synchronization
    __threadfence();
    dst[idx] = src[idx];
}
