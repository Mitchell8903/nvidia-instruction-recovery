// task: Parallel reduction for sum of kinetic energies (float kinetic_energy_per_body, shared memory reduction, cooperative group)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* kinetic_energies, float* result, int n_bodies) {
    __shared__ float s_data[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n_bodies) {
        s_data[tid] = kinetic_energies[i];
    } else {
        s_data[tid] = 0.0f;
    }

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
    }

    __syncthreads();  // Missing synchronization barrier

    // Write result for this block to global memory
    if (tid == 0) {
        atomicAdd(result, s_data[0]);
    }
}
