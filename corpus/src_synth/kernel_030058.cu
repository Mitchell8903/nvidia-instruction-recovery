// task: Prioritize edge flips based on the `in-circle` value (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   edge_flips: pointer to the array of edge flips, in_circle_values: pointer to the array of in-circle values, num_edges: number of edges
// bounds: edge_flips and in_circle_values must be valid pointers for at least num_edges elements. num_edges > 0.
// launch: grid-stride loop, each thread handles one edge flip

extern "C" __global__ void kernel_entry(float* edge_flips, float* in_circle_values, int num_edges) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < static_cast<long long>(num_edges)) {
        // Perform operation on edge_flip[index] based on in_circle_values[index]
        // Example: flip if in_circle_values[index] is negative
        if (in_circle_values[index] < 0.0f) {
            edge_flips[index] = -edge_flips[index];
        }
    }
}
