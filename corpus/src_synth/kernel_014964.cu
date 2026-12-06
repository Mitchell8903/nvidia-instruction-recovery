// task: Simulate muon decay products (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Simulate muon decay product calculation
    // Example: Assuming the decay produces an electron and a neutrino with equal energy
    float electron_energy = input[idx] / 2.0f;
    float neutrino_energy = input[idx] - electron_energy;

    // Store results in output array
    output[2 * idx + 1] = neutrino_energy;  // Out-of-bounds write
}
