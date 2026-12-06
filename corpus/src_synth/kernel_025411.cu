// task: Apply ReLU activation (float, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float relu(float x) {
    return x > 0 ? x : 0;
}

extern "C" __global__ void kernel_entry(float* input, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Injected out-of-bounds read vulnerability
        __syncthreads();
        float value = relu(input[idx]);
        input[idx] = value;
    }
}
