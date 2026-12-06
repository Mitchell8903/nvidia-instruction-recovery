// task: Image transpose (float, in-place square image)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < size && y < size) {
        // Removed the __syncthreads() here to introduce a race condition
        output[y * size + x] = input[x * size + y];
    }
}
