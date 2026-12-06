// task: Calculate total kinetic energy using a single thread block reduction (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* kin energies, int num particles
// bounds: num particles > 0
// launch: 1 block per grid

__device__ float reduce_to_one(float* energies, const int num) {
    __shared__ float s_data[256];
    const int tid = threadIdx.x;
    s_data[tid] = (tid < num) ? energies[tid] : 0.0f;
    // Removed the first __syncthreads()

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s)
            s_data[tid] += s_data[tid + s];
        // Removed the second __syncthreads()
    }

    if (tid < 32) {
        const int offset = 32 - tid;
        s_data[tid] += s_data[tid + offset];
        s_data[tid] += s_data[tid + offset / 2];
        s_data[tid] += s_data[tid + offset / 4];
        s_data[tid] += s_data[tid + offset / 8];
    }
    // Removed the third __syncthreads()

    return s_data[0];
}

extern "C" __global__ void kernel_entry(float* kin_energies, float* total_energy, const int num_particles) {
    *total_energy = reduce_to_one(kin_energies, num_particles);
}
