// task: Trapezoidal Rule for double Lorentzian function (1/(1+x^2)) with cooperative groups reduction with explicit L1 cache hints
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input array of x values, h: step size, n: number of points, result: output array for results
// bounds: x is long long, h is double, n is int, result is double pointer
// launch: grid stride loop with cooperative groups reduction

extern "C" __global__ void kernel_entry(const long long* x, const double* h, int n, double* result) {
    extern __shared__ double s_data[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int shared_idx = threadIdx.x;

    if (idx <= n) {  // Injected out-of-bounds read vulnerability
        double xi = static_cast<double>(x[idx]);
        s_data[shared_idx] = 1.0 / (1.0 + xi * xi);
    } else {
        s_data[shared_idx] = 0.0;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (shared_idx < s) {
            s_data[shared_idx] += s_data[shared_idx + s];
        }
        __syncthreads();
    }

    if (shared_idx == 0) {
        result[blockIdx.x] = h[blockIdx.x] * s_data[0] * 2.0;
    }
}
