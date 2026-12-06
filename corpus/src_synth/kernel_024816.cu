// task: Calculate Wald test statistic for GLM coefficients (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   X - pointer to input data matrix [rows * cols] (const float*)
//         y - pointer to target vector [rows] (const float*)
//         beta - pointer to coefficient vector [cols] (const float*)
//         rows - number of rows in the data matrix (int)
//         cols - number of columns in the data matrix (int)
// bounds: X and y must be allocated and accessible from device. rows > 0, cols > 0
// launch: grid stride loop over rows, each thread processes one row

extern "C" __global__ void kernel_entry(const float* X, const float* y, const float* beta, float* output, int rows, int cols) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= rows) return;

    float pred = 0.0f;
    for (int j = 0; j < cols; ++j) {
        pred += X[gid * cols + j] * beta[j];
    }

    const float residuals = y[gid] - pred;
    if (tid % 2 == 0) {
        atomicAdd(output, residuals * residuals);
    }
}
