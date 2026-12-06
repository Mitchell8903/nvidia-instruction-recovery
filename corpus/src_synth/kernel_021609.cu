// task: Evaluate float fitness and update global best using `atomicMin`.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   fitness - input array of floats, global_best - pointer to a single float for global best
// bounds: size is number of elements in fitness array, assumed positive and not zero
// launch: grid-stride loop across the fitness array

__device__ float max_of(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(float* fitness, float* global_best, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (index >= size) {
        return;
    }

    // Load the current fitness value
    float current_fitness = fitness[index];

    // Use non-atomic write to introduce a WAW race
    global_best[0] = max_of(current_fitness, *global_best);

    __syncthreads();
}
