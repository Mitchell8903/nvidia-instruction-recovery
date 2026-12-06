// task: Batched Trapezoidal Rule for double x times sine x (x*sin(x)) for batched functions, each result stored separately
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   N - number of points per function, B - batch size, X - input values, Y - output values
// bounds: N > 0, B > 0
// launch: (N+1)/2 blocks per grid, (B/32 + 1) threads per block

extern "C" __global__ void kernel_entry(int N, int B, const double* X, double* Y) {
    long long idx = blockIdx.x * blockDim.x * 32 + threadIdx.x * 32 + threadIdx.y;
    if (idx >= N * B) return;

    int batchIdx = idx / N;
    int pointIdx = idx % N;

    double x1 = X[batchIdx * N + pointIdx];
    double x2 = X[batchIdx * N + pointIdx]; // Out-of-bounds read here
    double y1 = x1 * sin(x1);
    double y2 = x2 * sin(x2);

    Y[idx] = (x2 - x1) * (y1 + y2) / 2.0;
}
