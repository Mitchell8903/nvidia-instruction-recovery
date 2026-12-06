// task: Generate risk factor scenarios using Copulas (double, Gaussian copula, N-dimensions)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   values - input data of N-dimensions, copula_params - parameters for the Gaussian copula, output - output risk factor scenarios
// bounds: values is a 2D array with dimensions [N][M], copula_params is a 1D array with M elements, output is a 2D array with dimensions [N][M]
// launch: N * M blocks, 1 thread per block

extern "C" __global__ void kernel_entry(double* values, double* copula_params, double* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int N = gridDim.y; // Number of dimensions
    int M = blockDim.x; // Number of scenarios

    long long row = idx / M;
    long long col = idx % M;

    // Bounds check for values and output access
    if (row >= N || col >= M) return;

    double sum = 0.0;
    for (int i = 0; i <= N; ++i) { // Out-of-bounds write here: accessing one past the end of copula_params
        // Bounds check for values access
        if (i >= N) continue;
        sum += values[row * N + i] * copula_params[i];
    }

    // Output bounds check
    output[row * M + col] = sum;
}
