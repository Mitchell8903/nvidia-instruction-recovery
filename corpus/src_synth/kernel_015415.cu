// task: Perform `float` atomic sum of internal energies across all particles.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(const float* __restrict__ internal_energies,
                                        float* __restrict__ result,
                                        int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(num_particles)) {
        return;
    }
    
    // Remove the sync thread
    atomicAdd(result, internal_energies[idx]);
}
