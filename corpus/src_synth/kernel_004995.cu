// task: Warp-level maximum `float` search using `__shfl_sync`
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float warp_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float tmp = __shfl_sync(0xFFFFFFFF, val, offset);
        if (tmp > val) {
            val = tmp;
        }
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Out-of-bounds write
        float max_val = warp_max(input[idx]);
        if (threadIdx.x == 0) {
            output[blockIdx.x] = max_val;
        }
    }
}
