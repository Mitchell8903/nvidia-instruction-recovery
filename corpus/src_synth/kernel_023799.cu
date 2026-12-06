// task: Laguerre's method for float polynomial roots (degree N)
// injection_type: safe

#include <cuda_runtime.h>

// args:   coefficients[N+1]: polynomial coefficients in increasing order of degree
// bounds: coefficients array is at least N+1 elements long, all grid/block sizes are positive
// launch: grid stride loop over roots; block size should be a power of 2 for efficient __syncthreads()
extern "C" __global__ void kernel_entry(float* coefficients, int N, float* roots) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x = 1.0f; // initial guess
    for (int i = 0; i < 10; ++i) { // max iterations
        float f = coefficients[N];
        float fp = 0.0f;
        for (int j = N - 1; j >= 0; --j) {
            f += x * coefficients[j];
            if (j > 0) fp += f / x + coefficients[j] * x;
        }
        float d = fp / f;
        x -= d;
    }
    roots[idx] = x;
}
