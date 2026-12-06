// task: Perform PCA on historical risk factors (double, covariance matrix calculation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - pointer to historical risk factors, n - number of samples, d - number of dimensions
// bounds: n > 0, d > 0
// launch: grid size (n + blockDim.x - 1) / blockDim.x, block size (d + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(double* data, double* covariance, int n, int d) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < n && col < d) {
        double sum = 0.0;
        for (int i = 0; i <= n; ++i) { // Intentional out-of-bounds read
            sum += data[i * d + row] * data[i * d + col];
        }
        covariance[row * d + col] = sum / n;
    }
}
