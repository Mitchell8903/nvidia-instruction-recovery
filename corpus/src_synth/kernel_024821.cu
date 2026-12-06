// task: Perform robust regression using least median of squares (LMS) subset selection step (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   X - input data points (n x d)
//         Y - target values (n)
//         n - number of data points
//         d - dimensionality of each data point
// bounds: n > 0, d > 0
// launch: grid-stride loop with enough threads to cover all data points
extern "C" __global__ void kernel_entry(const float* X, const float* Y, float* residuals, int n, int d) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (int i = 0; i < d; ++i) {
        residuals[idx] += X[idx * d + i] * X[idx * d + i];
    }
}
