// task: Batched Bisection for N intervals, storing results in a coalesced global memory write
// injection_type: safe

#include <cuda_runtime.h>

// args:   x (input values), a, b (interval bounds), tol (tolerance), n (number of intervals)
// bounds: 0 <= i < n, -1e6 <= x[i] <= 1e6, -1e6 <= a[i] <= b[i], tol > 0
// launch: gridDim.x * blockDim.x >= n

__device__ float bisect(float x, float a, float b, float tol) {
    while ((b - a) / 2 > tol) {
        float mid = (a + b) / 2;
        if (x < mid) {
            b = mid;
        } else {
            a = mid;
        }
    }
    return (a + b) / 2;
}

extern "C" __global__ void kernel_entry(float* x, float* a, float* b, float* result, int n, float tol) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        result[idx] = bisect(x[idx], a[idx], b[idx], tol);
    }
}
