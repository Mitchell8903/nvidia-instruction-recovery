// task: Replace worst float host nest with better cuckoo egg
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to float array, size: number of elements
// bounds: size > 0
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float worst = input[idx];
        for (int i = 1; i < size; ++i) {
            if (input[(idx + i) % size] > worst) {
                worst = input[(idx + i) % size];
            }
        }
        if (threadIdx.x == 0) { __syncthreads(); } // Divergent barrier
        input[idx] = worst;
    }
}
