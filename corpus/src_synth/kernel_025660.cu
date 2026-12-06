// task: Compute dot product of two sparse vectors (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input vector 1, y: input vector 2, n: size of the vectors, result: output dot product
// bounds: n > 0, x and y are not null pointers
// launch: grid-stride loop, each thread computes an element of the dot product

__device__ float dotProductElement(float* x, float* y, int index) {
    return x[index] * y[index];
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n, float* result) {
    long long globalIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIndex < n) {
        *result += dotProductElement(x, y, static_cast<int>(globalIndex));
    }
}
