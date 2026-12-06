// task: Element-wise square root and multiply for float32 (Y=X*sqrt(Z))
// injection_type: oob_write

// args:   X (input array), Y (output array), Z (input array)
// bounds: None
// launch: Grid-stride loop with bounds checking

#include <cuda_runtime.h>

__device__ float sqrt_and_mul(float x, float z) {
    return x * __fsqrt_rn(z);
}

extern "C" __global__ void kernel_entry(float* X, float* Y, float* Z, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Change from < to <=
        Y[idx] = sqrt_and_mul(X[idx], Z[idx]);
    }
}
