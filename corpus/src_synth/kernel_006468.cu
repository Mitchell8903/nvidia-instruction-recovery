// task: Calculate system kinetic energy (float, warp-level reduction).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   momentum: float array of velocities and momenta
// bounds: momentum has size [num_particles * 4] where each particle's data is [x, y, z, p]
// launch: (num_particles + 31) / 32 per block

__device__ float warp_reduce(float val) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    sdata[tid] = val;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* momentum, float* kinetic_energy) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_particles = gridDim.x * blockDim.x;

    if (idx < num_particles) {
        float px = momentum[idx * 4]; // unchanged
        float py = momentum[idx * 4 + 1];
        float pz = momentum[idx * 4 + 2];
        float p = momentum[idx * 4 + 3];

        float energy = 0.5f * (px * px + py * py + pz * pz) * p;
        kinetic_energy[blockIdx.x] += warp_reduce(energy);
    }
}
