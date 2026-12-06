// task: Evaluate custom high-dimensional fitness (float) with coalesced global memory reads.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input data, size: number of elements, scale: scaling factor for fitness evaluation
// bounds: size > 0, data is aligned to 16 bytes
// launch: gridDim.x * blockDim.x == size

__device__ float custom_fitness(float data) {
    // Example fitness function: square the input
    return data * data;
}

extern "C" __global__ void kernel_entry(const float* data, float* result, int size, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        // Coalesced global memory read
        float value = data[idx];
        
        // Apply scaling factor and compute fitness
        float fitness = custom_fitness(value * scale);
        
        // Introduce WAR race by removing __syncthreads() before the write
        // Store result in global memory
        result[idx] = fitness;
    }
}
