// task: Calculate gradient for multiple linear regression (∂MSE/∂w_j) using double data.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_y - pointer to the output values (double*), d_x - pointer to the input features (double**), n - number of samples, m - number of features, dw - pointer to the gradient (double*)
// bounds: n > 0, m > 0
// launch: blockDim.x = m, gridDim.x = 1

extern "C" __global__ void kernel_entry(double* d_y, double** d_x, int n, int m, double* dw) {
    const int j = blockIdx.x;
    if (j >= m) return;

    double grad = 0.0;
    for (long long i = 0; i < n; ++i) {
        double error = d_y[i] - (__ldg(d_x[i]) * __ldg(&d_x[i][j]));
        grad += error * __ldg(&d_x[i][j]);
    }

    // Removed the synchronization barrier
    dw[j] = grad;
}
