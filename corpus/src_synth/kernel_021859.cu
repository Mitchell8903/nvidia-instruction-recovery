// task: Find minimum fitness in a float population using `atomicMin`.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *population - input array of fitness values
// bounds: population is not empty
// launch: grid-stride loop, all blocks contribute to the result

extern "C" __global__ void kernel_entry(float *population) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    int pop_size = gridDim.x * blockDim.x;

    // Initialize shared memory
    __shared__ float min_fitness;
    if (threadIdx.x == 0) {
        min_fitness = population[index];
    }
    __syncthreads();

    // Grid-stride loop to find the minimum fitness in the population
    for (long long i = index + pop_size; i < gridDim.x * blockDim.x * pop_size; i += pop_size) {
        if (i < pop_size && population[i] < min_fitness) {
            min_fitness = population[i];
        }
    }

    // Reduce the minimum fitness found by all threads in a block
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        __syncthreads();
        if (threadIdx.x < stride) {
            if (min_fitness > min_fitness + stride * blockDim.x / 2) {
                min_fitness += stride * blockDim.x / 2;
            }
        }
    }

    // Write the minimum fitness found by this block to shared memory
    __syncthreads();
    population[index] = min_fitness;  // Injected write-after-write race here
}
