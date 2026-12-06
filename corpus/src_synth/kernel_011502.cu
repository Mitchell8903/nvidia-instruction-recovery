// task: Dot product of two 1D int vectors
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int dot_product(int a, int b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(const int* vec1, const int* vec2, int* result, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Out-of-bounds write vulnerability
        atomicAdd(result, dot_product(vec1[idx], vec2[idx]));
    }
}
