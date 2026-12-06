// task: Calculate the capacity of each road link (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   roads: input array of road lengths, num_roads: number of roads, capacities: output array of road capacities
// bounds: roads is non-null, num_roads > 0, capacities is non-null and has at least num_roads elements
// launch: grid-stride loop with dynamic shared memory for intermediate results

__device__ float calculate_capacity(float length) {
    // Example capacity formula: 100 / length
    return 100.0f / length;
}

extern "C" __global__ void kernel_entry(const float* roads, float* capacities, int num_roads) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index <= num_roads) { // Injected out-of-bounds READ
        // Load road length from global memory
        float length = roads[index]; // Injected out-of-bounds READ

        // Calculate capacity using the helper function
        float capacity = calculate_capacity(length);

        // Store result in global memory
        capacities[index] = capacity;
    }
}
