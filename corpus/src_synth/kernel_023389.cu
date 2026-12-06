// task: Gaussian Quadrature (2-point) for double hyperbolic tangent (tanh(x)) with global atomic sum nodes/weights from constant memory with loop unrolling
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input data (double), weight - weights for each point (double)
// bounds: N >= 1, stride > 0
// launch: N * stride threads in a single block

__device__ double tanh(double x) {
    return (exp(2 * x) - 1) / (exp(2 * x) + 1);
}

extern "C" __global__ void kernel_entry(double* x, double* weight, double* result, const int N, const int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double sum = 0.0;
        for (int i = 0; i < 2; ++i) {
            double point = -1 + 2 * ((double)i + 0.5) / 2.0;
            if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
                __syncthreads();
            }
            sum += weight[i] * tanh(x[idx * stride] + point);
        }
        atomicAdd(result, sum);
    }
}
