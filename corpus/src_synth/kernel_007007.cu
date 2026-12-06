// task: Compute derivative of potential energy with respect to an angle (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dUdphi: output array for derivatives; phi: input array of angles; 
// bounds: phi must be in the range [0, 2*pi]
// launch: 1D grid, block size 256

__device__ float potential_energy(float phi) {
    // Example potential energy function: U(phi) = sin(phi)
    return sinf(phi);
}

__device__ float derivative_of_potential_energy(float phi) {
    // Derivative of U(phi) = cos(phi)
    return cosf(phi);
}

extern "C" __global__ void kernel_entry(float* dUdphi, const float* phi, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Compute derivative of potential energy
    dUdphi[idx] = derivative_of_potential_energy(phi[idx]);
}
