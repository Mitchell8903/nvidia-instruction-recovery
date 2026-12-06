// task: Evaluate grid points for Becke partitioning using `__ldg` (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input array of points to evaluate (float)
// bounds: 0 <= i < n, 0 <= j < m
// launch: grid stride loop over i

extern "C" __global__ void kernel_entry(float* x, float* output, int n, int m) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float result = 0.0f;
    for (int j = 0; j < m; ++j) {
        float dx = x[i] - __ldg(&x[j]);
        if (dx > 1.0f || dx < -1.0f) continue;
        result += __ldg(&output[j]);
    }
    output[i] = result; // Remove the sync here
}
