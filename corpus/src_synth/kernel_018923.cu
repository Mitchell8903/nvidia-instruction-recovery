// task: Compute Ix_squared (float, Ix*Ix)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long x = blockIdx.x * blockDim.x + threadIdx.x;

    if (y < height && x < width) {
        long long index = y * width + x;
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        output[index] = square(input[index]);
    }
}
