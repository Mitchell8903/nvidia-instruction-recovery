// task: CEM calculate relative permeability from measured data (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* data, int n_samples, float* rel_permeability
// bounds: n_samples > 0
// launch: grid stride loop with n_samples elements per block

__device__ float calculateRelativePermeability(float sample) {
    // Example calculation: return sample * sample;
    return sample;
}

extern "C" __global__ void kernel_entry(float* data, int n_samples, float* rel_permeability) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_samples) {
        return;
    }

    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    rel_permeability[idx] = calculateRelativePermeability(data[idx]);
}
