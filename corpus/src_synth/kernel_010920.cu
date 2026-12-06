// task: Evaluate risk contribution using Euler allocation (double, partial derivative approximation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input data array
// bounds: data is a 2D array with dimensions [n][m], where n and m are positive integers
// launch: gridDim.x = ceil(n / blockDim.x), gridDim.y = ceil(m / blockDim.y)

extern "C" __global__ void kernel_entry(double* data, int n, int m) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= n || col >= m) return;

    double risk_contribution = 0.0;
    for (int i = 0; i <= m; ++i) { // Out-of-bounds write here
        if (i != col) {
            risk_contribution += data[row * m + i] * (data[row * m + col] - data[row * m + i]) / (col - i);
        }
    }

    __syncthreads();

    data[row * m + col] = risk_contribution;
}
