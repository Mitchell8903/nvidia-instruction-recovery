// task: Calculate total potential energy from accumulated forces (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double* forces - pointer to array of forces
// bounds: Forces array is at least size gridDim.x * blockDim.x
// launch: Launch with at least one thread per force element

__device__ double calculateForce(double force) {
    return force * force; // Example operation, replace with actual calculation
}

extern "C" __global__ void kernel_entry(double* forces, double* total_energy) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double local_energy = calculateForce(forces[idx]);
    __shared__ double shared_energy[256];

    shared_energy[threadIdx.x] = local_energy;
    // Removed __syncthreads() here to introduce WAR race
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_energy[threadIdx.x] += shared_energy[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(total_energy, shared_energy[0]);
    }
}
