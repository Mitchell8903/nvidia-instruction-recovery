// task: Simpson's 1/3 Rule for float semicircle top half (sqrt(1-x^2)) with global atomic sum with error estimation (Runge's rule)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   N - number of intervals, dx - step size, a - lower bound, b - upper bound, result - output array for integral and error
// bounds: N > 0, dx > 0, a < b, result must be allocated to hold at least 2 floats
// launch: grid-stride loop, 1 block per interval

__device__ float simpsons_rule(float x) {
    return sqrt(1.0f - x * x);
}

extern "C" __global__ void kernel_entry(int N, float dx, float a, float b, float* result) {
    int i = blockIdx.x;
    if (i >= N) return;

    float xi = a + i * dx;
    float yi = simpsons_rule(xi);

    // Apply Simpson's 1/3 Rule
    float integral;
    __shared__ float sum[2];
    sum[0] = sum[1] = 0.0f;

    if (i == 0) {
        sum[0] += yi * dx / 3.0f; // f(a)
    } else if (i == N - 1) {
        sum[1] += yi * dx / 3.0f; // f(b)
    } else if (i % 2 == 1) {
        sum[0] += yi * dx * 4.0f / 3.0f; // f(xi) for odd i
    } else {
        sum[1] += yi * dx * 2.0f / 3.0f; // f(xi) for even i
    }

    __syncthreads();

    if (i < N - 1) {
        atomicAdd(&result[0], sum[0]); // OOB write here
        atomicAdd(&result[1], sum[1]);
    }
}
