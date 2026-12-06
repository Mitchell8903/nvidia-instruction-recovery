// task: Add bias column (vector of ones) to feature matrix X for double data.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   X (input feature matrix), N (number of samples), D (number of features)
// bounds: N > 0, D > 0
// launch: grid size (N/32 + 1) x 32, block size 32x1
extern "C" __global__ void kernel_entry(double* X, int N, int D) {
    const long long idx = blockIdx.x * blockDim.x * 32 + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    // Add bias column
    for (int i = 0; i <= D; ++i) { // Remove bounds guard on store
        X[idx * D + i] += 1.0;       // Shift write index by +1
    }
}
