// task: Compute `float` SPH entropy production rate.
// injection_type: oob_read

#include <cuda_runtime.h>

#define PI 3.14159265358979f

__device__ float compute_entropy(float density, float pressure) {
    return (pressure - density * density / 3.0f) / (density * log(density));
}

extern "C" __global__ void kernel_entry(const float* densities, const float* pressures, float* entropies, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numParticles) {  // Change to allow out-of-bounds read
        entropies[idx] = compute_entropy(densities[idx], pressures[idx]);
    }
}
