// task: Calculate twist for N robot links (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculateTwist(int linkIndex) {
    // Dummy implementation for demonstration purposes
    return static_cast<float>(linkIndex * 0.1);
}

extern "C" __global__ void kernel_entry(float* twistOut, const float* twistIn, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (threadIdx.x % 2 == 0) {
        twistOut[idx] = calculateTwist(idx);
        __syncthreads();
    }
}
