// task: BEM 2D calculation of sound pressure at interior points (complex float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   positions: array of complex floats representing point sources
// bounds: positions is a pointer to an array of complex floats with length N * 2
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(const float* positions, float* pressures, int N, int num_sources) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float p_sum = 0.0f;
    for (int s = 0; s < num_sources; ++s) {
        long long pos_idx = static_cast<long long>(s) * 2;
        const float dx = positions[pos_idx] - positions[static_cast<long long>(idx) * 2];
        const float dy = positions[pos_idx + 1] - positions[static_cast<long long>(idx) * 2 + 1];

        if (dx == 0.0f && dy == 0.0f) continue; // Skip self-source

        const float r = sqrt(dx * dx + dy * dy);
        if (r == 0.0f) continue; // Avoid division by zero

        p_sum += 1.0f / r;
    }

    pressures[idx] = p_sum;
}
