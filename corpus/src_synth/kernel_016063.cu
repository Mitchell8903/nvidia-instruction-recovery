// task: Update cloud base height dynamically (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   cloud_base_height [pointer to float] - pointer to the cloud base height
// bounds: gridDim.x * blockDim.x >= 1, block size <= 256
// launch: gridDim.x * blockDim.x must be equal to 1

extern "C" __global__ void kernel_entry(float* cloud_base_height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx == 0) {
        // Simulate updating cloud base height
        *cloud_base_height += 1.0f;
    }

    __syncthreads();
}
