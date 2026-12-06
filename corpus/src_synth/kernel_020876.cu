// task: Fused Linear + Bias + Leaky ReLU (double precision)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data[2*N], out_data[N], weights[N], bias[N], alpha: Leaky ReLU slope
// bounds: N > 0, input indices in [0, 2N-1]
// launch: gridDim.x * blockDim.x = N

__device__ double relu(double x, double alpha) {
    return fmax(x, alpha * x);
}

extern "C" __global__ void kernel_entry(const double* in_data, double* out_data, const double* weights, const double* bias, double alpha, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Compute linear combination
    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
        sum += weights[i] * in_data[2*idx + i];
    }

    // Add bias
    sum += bias[idx];

    // Apply Leaky ReLU
    out_data[idx] = relu(sum, alpha);
}
