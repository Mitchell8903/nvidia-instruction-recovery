// task: Warp-level Bisection for float function using `__shfl_sync` for interval communication
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ float shared_data[32];
    shared_data[threadIdx.x] = input[idx];
    __syncthreads();

    for (unsigned int s = 1; s < 32; s *= 2) {
        if (threadIdx.x >= s && threadIdx.x - s < size) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x - s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) output[blockIdx.x] = shared_data[31];
}
