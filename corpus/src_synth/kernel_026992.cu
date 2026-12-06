// task: Simulate block-based vector quantization on `float` image patches.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_in: Input image patches, size [blockDim.x * blockDim.y * blockDim.z]
// bounds: block size must be a power of 2
// launch: gridDim.x == gridDim.y == gridDim.z == 1

extern "C" __global__ void kernel_entry(float* d_in) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < blockDim.x) {
        float value = d_in[idx];
        // Example operation: clamp the value between -1.0 and 1.0
        d_in[idx] = max(-1.0f, min(value, 1.0f));
    }
    __syncthreads(); // Divergent thread vulnerability
}
