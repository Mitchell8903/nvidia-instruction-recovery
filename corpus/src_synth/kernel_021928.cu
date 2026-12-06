// task: Evaluate float fitness for a custom combinatorial problem.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   char* input_data - pointer to input data array of size gridSize * blockDim.x
// bounds: gridDim.x > 0, blockDim.x > 0
// launch: gridSize * blockDim.x must be a multiple of 32

__device__ float fitness_function(float value1, float value2) {
    // Example fitness function: return the absolute difference between two values
    return fabsf(value1 - value2);
}

extern "C" __global__ void kernel_entry(char* input_data) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) {
        return; // Bounds check for global memory access
    }

    float value1 = 0.0f, value2 = 0.0f;

    // Example operation: sum the first two elements in the input data array
    if (idx < (gridDim.x * blockDim.x - 1)) {
        value1 = __ldg(&input_data[idx * sizeof(float)]);
        value2 = __ldg(&input_data[(idx + 1) * sizeof(float)]);
    }

    float fitness = fitness_function(value1, value2);

    // Example operation: write the fitness to a hypothetical output array
    if (idx < gridDim.x * blockDim.x - 1) {
        input_data[idx * sizeof(float)] = fitness;
    }
}
