// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with output accumulation to existing sparse vector)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input vector, y - output vector (accumulated sparse result)
// bounds: x, y are valid arrays of length n
// launch: 1D grid with blockDim.x threads per block, gridDim.x blocks
extern "C" __global__ void kernel_entry(float* x, float* y) {
    long long n = blockDim.x * gridDim.x;
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i++) {
        if (y[i] != 0.0f) { // bounds check for non-zero elements
            atomicAdd(&y[i], x[i]);
            y[i+1] = x[i]; // out-of-bounds write
        }
    }
}
