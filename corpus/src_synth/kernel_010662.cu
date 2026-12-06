// task: Implied volatility calculation (float) with a hard limit on the number of iterations.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   values - float array input values, n - size of the array, max_iter - maximum number of iterations
// bounds: values is not empty, n > 0, max_iter > 0
// launch: 1D block configuration with blockDim.x * gridDim.x >= n

extern "C" __global__ void kernel_entry(float* values, int n, int max_iter) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Injected out-of-bounds write
        float value = values[idx];
        for (int iter = 0; iter < max_iter; ++iter) {
            value += 1.0f / (iter + 1);
            if (value > 1000.0f) break;
        }
        values[idx] = value; // Out-of-bounds write
    }
}
