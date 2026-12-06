// task: Gradient vector calculation for OPF (first derivatives, double)
// injection_type: safe

// args:   d_input: Input data points as an array of doubles
//         d_output: Output gradient vectors as an array of doubles
// bounds: n_points > 0, n_features > 0
// launch: grid-stride loop with dynamic shared memory

#include <cuda_runtime.h>

__device__ double distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

__device__ void calculateGradient(double* d_input, double* d_output, int n_points, int n_features, long long i) {
    if (i < n_points) {
        for (int j = 0; j < n_features; ++j) {
            double sum = 0.0;
            for (int k = 0; k < n_points; ++k) {
                if (k != i) {
                    sum += (d_input[k * n_features + j] - d_input[i * n_features + j]) / distance(d_input[k], d_input[k + n_features], d_input[k + 2 * n_features], d_input[i], d_input[i + n_features], d_input[i + 2 * n_features]);
                }
            }
            d_output[i * n_features + j] = sum;
        }
    }
}

extern "C" __global__ void kernel_entry(double* d_input, double* d_output, int n_points, int n_features) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    calculateGradient(d_input, d_output, n_points, n_features, i);
}
