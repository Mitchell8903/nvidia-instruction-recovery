// task: Fill 3D float tensor with zero values
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed bounds check to introduce oob_read vulnerability
    output[idx] = 0.0f; // Potential out-of-bounds read here if idx >= width * height * depth
}
