// task: Deposit `float` particle charge using `int` atomic operations for thread-safe updates.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_size - total number of particles to deposit
// bounds: 0 <= particle_idx < grid_size
// launch: block_size must be a power of two and <= grid_size

__device__ float calculate_charge(int particle_idx, int grid_size) {
    // Example charge calculation based on particle index
    return static_cast<float>(particle_idx * 0.1);
}

extern "C" __global__ void kernel_entry(float* charges, const int* particles, int grid_size) {
    extern __shared__ float shared_charges[];

    int particle_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_idx >= grid_size) return;

    // Calculate charge for the current particle
    float particle_charge = calculate_charge(particle_idx, grid_size);

    // Initialize shared memory
    shared_charges[threadIdx.x] = 0.0f;
    __syncthreads();

    // Atomic deposit of charge into shared memory
    atomicAdd(&shared_charges[threadIdx.x], particle_charge);
    // Removed the second syncthreads here to introduce WAR

    // Write back to global memory from shared memory (if necessary)
    if (threadIdx.x == 0) {
        charges[blockIdx.x] = shared_charges[0];
    }
}
