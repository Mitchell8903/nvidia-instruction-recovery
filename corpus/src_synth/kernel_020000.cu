// task: Update atomic charges using a charge transfer model (float, iterative).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* charges - input/output array of charges to be updated
// bounds: charges array is at least size num_particles
// launch: gridDim.x * blockDim.x >= num_particles

__device__ void update_charge(float& charge, float delta) {
    atomicAdd(&charge, delta);
}

extern "C" __global__ void kernel_entry(float* charges, float* deltas, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    if (threadIdx.x < 128) { // Divergent thread barrier
        __syncthreads();
    }
    update_charge(charges[idx], deltas[idx]);
}
