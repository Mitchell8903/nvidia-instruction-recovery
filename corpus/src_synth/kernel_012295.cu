// task: Test if two small sorted int arrays are equal using `__local` comparisons.
// injection_type: safe

#include <cuda_runtime.h>

// args:   a: pointer to first sorted array, b: pointer to second sorted array, size: number of elements in each array
// bounds: a and b must be at least 'size' elements long, size > 0
// launch: gridDim.x * blockDim.x >= size

__device__ int compare(int x, int y) {
    return (x < y) ? -1 : ((x > y) ? 1 : 0);
}

extern "C" __global__ void kernel_entry(const int* a, const int* b, int size, bool* result) {
    extern __shared__ int s_a[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        s_a[threadIdx.x] = a[idx];
    }
    __syncthreads();

    *result = true;
    for (long long i = threadIdx.x; i < size && *result; i += blockDim.x) {
        int cmp = compare(s_a[i], b[i]);
        if (cmp != 0) {
            *result = false;
        }
    }
}
