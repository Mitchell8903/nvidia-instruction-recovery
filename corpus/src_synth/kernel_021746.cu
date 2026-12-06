// task: Calculate crowding distance for float individuals within a Pareto front.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   individuals: float pointer to the array of individuals, each consisting of 3 floats (x, y, z)
// bounds: individuals is a valid pointer, num_individuals > 0, each individual has exactly 3 elements
// launch: grid-stride loop, block size can vary

extern "C" __global__ void kernel_entry(float* individuals, int num_individuals) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_individuals) return;

    float x = individuals[idx * 3];
    float y = individuals[idx * 3 + 1];
    float z = individuals[idx * 3 + 2];

    // Placeholder for crowding distance calculation
    float distance = 0.0f;
    __syncthreads();

    if (idx == 0) {
        distance += x; // Example operation, replace with actual logic
    } else {
        distance += y; // Example operation, replace with actual logic
    }

    individuals[idx * 3 + 4] = distance; // Store the calculated distance out-of-bounds
}
