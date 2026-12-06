// task: Update a state vector using a time-dependent Schrödinger equation propagator (e.g., split-operator), complex float.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void apply_potential(float* psi, const float* V, int N) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
        psi[i] *= exp(-V[i]);
    }
}

extern "C" __global__ void kernel_entry(float* d_psi, const float* d_V, int N, float dt) {
    // Initialize shared memory
    extern __shared__ float s_psi[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;
    s_psi[threadIdx.x] = d_psi[idx];
    // Removed the syncthreads() here

    // Apply potential
    apply_potential(s_psi, d_V, N);

    // Update state vector
    d_psi[idx] = s_psi[threadIdx.x] * exp(-0.5f * dt);
}
