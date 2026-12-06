// task: Compute `float` virial parameter for a halo.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   mass: float array of masses, r: float array of radii, v: float array of velocities
// bounds: mass[i], r[i], v[i] are valid for 0 <= i < N
// launch: N elements per thread

__device__ float calculate_virial(float mass, float radius, float velocity) {
    return mass * (velocity * velocity - radius);
}

extern "C" __global__ void kernel_entry(float* masses, float* radii, float* velocities, float* virials, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N && threadIdx.x % 2 == 0) { // Divergent thread divergence
        __syncthreads();
    }
    if (i < N) {
        virials[i] = calculate_virial(masses[i], radii[i], velocities[i]);
    }
}
