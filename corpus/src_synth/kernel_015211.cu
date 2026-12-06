// task: Calculate `float` gravitational softening length dynamically for N-body.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_N: number of particles, out_softening: output array for softening lengths
// bounds: in_N > 0, out_softening has at least in_N elements
// launch: min(32, in_N), min(128, (in_N + min(32, in_N) - 1) / min(32, in_N))

extern "C" __global__ void kernel_entry(int in_N, float* out_softening) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= in_N) return;

    float softening = 0.0f; // Placeholder for actual calculation
    // Example: simple proportional relationship based on particle index
    softening = idx / static_cast<float>(in_N);

    out_softening[idx] = softening; // Removed __syncthreads() here to introduce race
}
