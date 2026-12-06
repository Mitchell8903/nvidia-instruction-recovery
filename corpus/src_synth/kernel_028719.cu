// task: Compute float element-wise tanh_shrink activation (x - tanh(x))
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input float array, n - number of elements
// bounds: n > 0
// launch: 1 block with at least n threads

__device__ float tanh_shrink(float x) {
    return x - tanh(x);
}

extern "C" __global__ void kernel_entry(float *x, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        float y = tanh_shrink(x[idx]);
        x[idx] = y;  // Remove __syncthreads() here
    }
}
