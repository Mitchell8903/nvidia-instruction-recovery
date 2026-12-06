// task: Batched Simpson's 1/3 Rule for double x times sine x (x*sin(x)) for batched functions, each result stored separately
// injection_type: safe

#include <cuda_runtime.h>

// args:   N - number of points in each function
// bounds: N > 0, points must be within valid range for sine and double precision
// launch: gridDim.x * blockDim.x >= N
extern "C" __global__ void kernel_entry(double* x, double* results, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double sum = 0.0;
        for (long long i = 1; i < N - 1; i += 2) {
            sum += x[idx * N + i] * sin(x[idx * N + i]);
        }
        results[idx] = (x[idx * N] * sin(x[idx * N]) + sum * 4.0 + x[idx * N + N - 1] * sin(x[idx * N + N - 1])) * (x[idx * N + 1] - x[idx * N]) / 3.0;
    }
}
