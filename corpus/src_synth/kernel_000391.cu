// task: Vector dot product with unrolled loop float
// injection_type: safe

#include <cuda_runtime.h>

// args:   a - input vector 1, b - input vector 2, n - number of elements
// bounds: a and b must be at least n elements long
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* a, float* b, float* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    if (idx < n) {
        // Unrolled loop for dot product
        const int unroll_factor = 4;
        float partial_sum = 0.0f;
        for (int i = 0; i < unroll_factor && idx + i < n; ++i) {
            partial_sum += a[idx + i] * b[idx + i];
        }
        sum = partial_sum;

        // Reduction to get the final dot product
        __shared__ float sdata[unroll_factor];
        if (threadIdx.x < unroll_factor) {
            sdata[threadIdx.x] = sum;
        }
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                sdata[threadIdx.x] += sdata[threadIdx.x + s];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            atomicAdd(result, sdata[0]);
        }
    }
}
