// task: Compute a single step of the Metropolis-Hastings algorithm (int, evaluate energy change for proposed state)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float evaluate_energy(int x) {
    // Simple harmonic potential
    return x * x;
}

extern "C" __global__ void kernel_entry(int* accept, int x_new) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 100) {
        return;
    }

    int current_energy = evaluate_energy(idx);
    int proposed_energy = evaluate_energy(x_new);

    float energy_change = proposed_energy - current_energy;

    // Metropolis-Hastings acceptance criterion
    float accept_prob = expf(-energy_change);

    __syncthreads(); // Missing synchronization barrier

    if (accept_prob > 1.0f) {
        atomicAdd(accept, 1);
    }
}
