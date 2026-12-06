// task: Inverse Distance Weighting 1D interpolation (p=3, double)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double idw(double x, double* xs, double* ys, int n) {
    double sum_weights = 0.0;
    double sum_values = 0.0;
    for (int i = 0; i <= n; ++i) { // Change '<' to '<='
        if (xs[i] != x) {
            double dx = xs[i] - x;
            double weight = pow(1.0 / abs(dx), 3);
            sum_weights += weight;
            sum_values += ys[i] * weight;
        }
    }
    return sum_weights > 0 ? sum_values / sum_weights : 0.0;
}

extern "C" __global__ void kernel_entry(double* xs, double* ys, double* output, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        output[index] = idw(index, xs, ys, n);
    }
}
