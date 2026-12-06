// task: Warp-level masked load into shared memory (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float warp_masked_load(float* global_ptr, int idx, unsigned mask) {
    __shared__ float s_data[32];
    int tid = threadIdx.x;
    s_data[tid] = __shfl_sync(mask, global_ptr[idx], tid);
    return s_data[tid];
}

extern "C" __global__ void kernel_entry(float* input, float* output, unsigned mask) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 32) {
        output[idx] = warp_masked_load(input, idx, mask);
    }
}
