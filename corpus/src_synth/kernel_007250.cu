// task: Copy data between global memory buffers (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* dst, const float* src, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Missing barrier here
        dst[idx] = src[idx];
    }
}
