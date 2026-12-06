// task: Initialize float2 array with complex zeros for IFFT
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed bounds check
    if (idx <= size) {
        output[idx].x = 0.0f; // Out-of-bounds write here
        output[idx].y = 0.0f;
    }
}
