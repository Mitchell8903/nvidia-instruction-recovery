// task: Compute gradient of the exchange-correlation energy (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   energies: input array of size N containing the energies
// bounds: 0 <= idx < N
// launch: N threads, 1 block

__device__ float compute_exchange_correlation(float energy) {
    // Dummy implementation for demonstration purposes
    return energy * 0.5f;
}

extern "C" __global__ void kernel_entry(const float* energies, float* gradients, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float energy = energies[idx];
    gradients[idx] = compute_exchange_correlation(energy);
}
