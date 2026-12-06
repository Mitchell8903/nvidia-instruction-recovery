// task: Calculate the average gene value for a float population.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int population_size) {
    // args:   input - pointer to the input float array
    // bounds: input must be at least of size population_size
    // launch: grid size * block size >= population_size

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < population_size) {
        output[index] = input[index]; // Removed __syncthreads()
    }
}
