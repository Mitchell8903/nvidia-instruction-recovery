// task: Calculate density using block-wide shared memory for neighbor data (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   neighbors_data - pointer to neighbor data (float), num_neighbors - number of neighbors, density_factor - factor for density calculation (float)
// bounds: num_neighbors is positive
// launch: grid stride loop, one block per thread

__device__ float calculate_density(float* neighbors_data, int num_neighbors, float density_factor) {
    float local_density = 0.0f;
    for (int i = 0; i <= num_neighbors; ++i) { // Out-of-bounds write here
        local_density += neighbors_data[i];
    }
    return local_density * density_factor;
}

extern "C" __global__ void kernel_entry(float* densities, float* neighbors_data, int* num_neighbors, float density_factor, int num_threads) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < num_threads) {
        int num_neighbors_per_thread = num_neighbors[tid];
        float* thread_neighbors = &neighbors_data[tid * num_neighbors_per_thread];
        float density = calculate_density(thread_neighbors, num_neighbors_per_thread, density_factor);
        densities[tid] = density;
    }
}
