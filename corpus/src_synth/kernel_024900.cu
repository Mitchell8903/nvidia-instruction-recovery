// task: Compute Cook's distance for influential points in linear regression (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   X - input matrix of features, y - target vector, betas - output coefficients, leverage - output leverage values, residuals - output residuals
// bounds: X is n x p, y is n x 1, betas is 1 x (p+1), leverage is n x 1, residuals is n x 1, n > p
// launch: grid stride loop over rows, each block processes a subset of rows

__device__ float compute_leverage(float* X, int row, int p) {
    float leverage = 0.0f;
    for (int i = 0; i < p + 1; ++i) {
        leverage += X[row * (p + 1) + i] * X[row * (p + 1) + i];
    }
    return leverage;
}

extern "C" __global__ void kernel_entry(float* X, float* y, float* betas, float* leverage, float* residuals, int n, int p) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n) {
        float residual = 0.0f;
        for (int i = 0; i < p + 1; ++i) {
            residual += betas[i] * X[row * (p + 1) + i];
        }
        residuals[row] = y[row] - residual;

        float leverage_value = compute_leverage(X, row, p);
        leverage[row] = leverage_value;

        float hat_matrix_diagonal = leverage_value;
        float studentized_residual = residuals[row] / sqrt(1.0f - hat_matrix_diagonal);

        // Cook's distance calculation
        float cook_distance = studentized_residual * studentized_residual * (hat_matrix_diagonal * (1.0f - hat_matrix_diagonal)) / (n - p - 1);
        betas[(row + n) % (n + p + 1)] = cook_distance; // OOB WRITE HERE
    }
}
