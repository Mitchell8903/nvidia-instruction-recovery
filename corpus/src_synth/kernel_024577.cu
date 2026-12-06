// task: Initialize Momentum optimizer velocities (v) to zeros for float weights.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   w - input weights of shape (n, m)
// bounds: n > 0, m > 0
// launch: grid stride loop over elements

extern "C" __global__ void kernel_entry(float* v, int n, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n * m)) return;

    // Injected WAW data race: removed atomic write and serialisation guard
    v[idx] = 0.0f; // Non-atomic write
}
