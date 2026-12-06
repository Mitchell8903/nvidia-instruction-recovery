// task: Compute the density for multiphase flow from individual phase fractions (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   phase_fractions: array of phase fractions (float)
// bounds: phase_fractions must be allocated and accessible on device with size num_phases
// launch: grid-stride loop over num_phases, block size up to 256

__device__ float compute_density(float fraction) {
    return 1.0f - fraction; // Simplified density calculation for demonstration
}

extern "C" __global__ void kernel_entry(const float* phase_fractions, float* densities, int num_phases) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_phases) { // Out-of-bounds READ: change '<' to '<='
        densities[idx] = compute_density(phase_fractions[idx]);
    }
}
