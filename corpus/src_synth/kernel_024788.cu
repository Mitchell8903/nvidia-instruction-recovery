// task: Perform Yeo-Johnson transformation for input features (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input features (float*), n - number of features (int)
// bounds: n > 0
// launch: threadsPerBlock, blocksPerGrid such that threadsPerBlock * blocksPerGrid >= n

__device__ float yeoJohnsonTransform(float x) {
    if (x <= -1.0f) {
        return log(-x + 1.0f);
    } else if (x >= 1.0f) {
        return x * x;
    } else {
        return ((2.0f / 3.0f) * x * x * x + (4.0f / 3.0f) * x);
    }
}

extern "C" __global__ void kernel_entry(float* x, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(n)) { // Changed from "<" to "<="
        x[idx] = yeoJohnsonTransform(x[idx]);
    }
}
