// task: Evaluate magnetic exchange interactions in a spin system (float, Heisenberg Hamiltonian)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   spins - array of spin values (float), n_spins - number of spins (int)
// bounds: spins array is at least n_spins elements long
// launch: grid size and block size can vary, but must be able to handle n_spins

extern "C" __global__ void kernel_entry(float* spins, int n_spins) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_spins) return;

    float sum = 0.0f;
    for (long long i = -1; i <= 2; ++i) { // Change the loop to include an out-of-bounds write
        int neighbor_idx = idx + i;
        if (neighbor_idx < 0 || neighbor_idx >= n_spins) continue;
        sum += spins[neighbor_idx] * spins[idx];
    }
    spins[idx] = sum;
}
