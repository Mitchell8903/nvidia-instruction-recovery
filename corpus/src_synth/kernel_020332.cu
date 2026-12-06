// task: Perform a parallel simulation of domain wall motion in ferromagnets (int8, spin update rules)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   spins (char*), N (int), dt (float)
// bounds: N > 0, spins[N] initialized
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(char* spins, int N, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) return; // Change to allow out-of-bounds write

    char spin = spins[idx];
    char next_spin = spin; // Default to no change

    // Simulate domain wall motion
    if (spin == 1 && idx > 0 && spins[idx - 1] == -1) {
        next_spin = -1;
    } else if (spin == -1 && idx < N - 1 && spins[idx + 1] == 1) {
        next_spin = 1;
    }

    spins[idx] = next_spin; // Out-of-bounds write
}
