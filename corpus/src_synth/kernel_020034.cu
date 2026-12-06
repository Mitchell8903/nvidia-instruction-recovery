// task: Perform a numerical integration of a molecular property over time (float, trapezoidal).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: input data array (float)
// bounds: 0 <= i < N
// launch: N = blockDim.x * gridDim.x

__device__ float trapezoidal_rule(float* x, int i) {
    if (i == 0 || i == blockDim.x * gridDim.x - 1) return x[i];
    return 0.5f * (x[i] + x[i + 1]);
}

extern "C" __global__ void kernel_entry(float* output, float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < blockDim.x * gridDim.x) {
        output[blockIdx.x] = trapezoidal_rule(x, i + 1);  // out-of-bounds write
    }
}
