// task: Find best float cuckoo egg position globally
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   eggs: array of float cuckoo eggs
// bounds: eggs is a pointer to an array with at least num_eggs elements
// launch: grid-stride loop, num_threads = num_eggs

__device__ float find_best_egg(float egg) {
    // Placeholder for the actual best-egg finding logic
    return egg; // Simplified example
}

extern "C" __global__ void kernel_entry(float* eggs, int num_eggs, float* best_egg) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_eggs) {
        return;
    }

    float current_best = eggs[idx];
    for (long long i = 0; i <= num_eggs; ++i) { // Injection: change "<" to "<="
        current_best = fmaxf(current_best, find_best_egg(eggs[i]));
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        best_egg[blockIdx.x] = current_best;
    }
}
