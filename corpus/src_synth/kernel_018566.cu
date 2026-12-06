// task: Gather-sum elements from a sparse matrix (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out, const float* values, const int* indices, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float sum = 0.0f;
    for (; i < n; i += gridDim.x * blockDim.x) {
        int index = indices[i];
        if (index >= 0 && index <= n) { // Injected out-of-bounds write here
            sum += values[index];
        }
    }

    out[blockIdx.x] = sum;
}
