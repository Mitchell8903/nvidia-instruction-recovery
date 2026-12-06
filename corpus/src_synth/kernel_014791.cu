// task: Generate Sobol float sequence and apply a scrambling permutation to coordinates.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_output: output array for sobol points
// bounds: N x 3 points, 0 <= index < N, 0 <= dim < 3
// launch: (N + 255) / 256, 1, 1

extern "C" __global__ void kernel_entry(float* d_output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Sobol sequence generator constants
    const float a = 25.42101f; // Magic constant for Sobol generator
    const unsigned int scramble = 689135552u; // Scramble seed

    // Initialize Sobol point
    float x[3] = {0.0f, 0.0f, 0.0f};
    unsigned int s[3] = {scramble * idx}; // Initialize scrambling state

    for (int dim = 0; dim < 3; ++dim) {
        if ((idx & (1 << dim)) != 0) {
            x[dim] = a * x[dim];
            s[dim] ^= scramble;
        }
    }

    d_output[idx + 0 * N] = x[0];
    d_output[idx + 1 * N] = x[1];
    d_output[idx + 2 * N] = x[2];

    // Introduce barrier divergence
    if (idx % 2 == 0) {
        __syncthreads();
    }
}
