// task: Calculate potential energy for a cosine dihedral (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   k - force constant, theta0 - equilibrium angle in radians, phi - current angle in radians
// bounds: 0 <= k <= 1e6, 0 <= theta0 <= pi, 0 <= phi <= 2*pi
// launch: grid-stride loop; each thread computes energy for one atom's dihedral

__device__ float potential_energy(float k, float theta0, float phi) {
    float diff = phi - theta0;
    float cos_diff = cosf(diff);
    return -k * (1.0f + cos_diff * cos_diff);
}

extern "C" __global__ void kernel_entry(float* energies, const float* ks, const float* theta0s, const float*phis, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float k = ks[idx];
    float theta0 = theta0s[idx];
    float phi = phis[idx];

    energies[idx] = potential_energy(k, theta0, phi); // WAW race here
}
