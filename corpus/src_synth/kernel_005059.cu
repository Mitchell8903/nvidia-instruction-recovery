// task: Search `float` array for first positive number
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, int size, int* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    for (int i = idx; i < size; i += gridDim.x * blockDim.x) {
        if (input[i] > 0.0f) {
            atomicExch(output, 1);
            __syncthreads(); // Divergent barrier
            return;
        }
    }

    atomicExch(output, 0);
}
