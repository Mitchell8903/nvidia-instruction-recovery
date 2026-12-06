// task: Compute the Hessian-vector product for vibrational modes (double, finite difference).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input vector, h - step size, v - vibration mode, r - result vector
// bounds: 0 <= i < N, where N is the size of the vectors
// launch: grid stride loop with block size of at least 128

extern "C" __global__ void kernel_entry(double* x, double h, double* v, double* r) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = gridDim.x * blockDim.x;

    if (idx < N) {
        // Remove atomicAdd to introduce WAW race
        // r[idx] = 0.0;
        for (int i = -1; i <= 1; ++i) {
            if (i != 0) {
                long long j = idx + i;
                if (j >= 0 && j < N) {
                    r[idx] += ((v[j] * v[j]) / (2.0 * h)) * (x[j] - x[idx]);
                }
            } else {
                r[idx] += (v[idx] * v[idx]) * (x[idx] - x[idx]);
            }
        }
    }
}
