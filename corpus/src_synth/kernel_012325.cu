// task: Cardinality of an int array containing negative numbers.
// injection_type: safe

#include <cuda_runtime.h>

__device__ int count_negative(int num) {
    return (num < 0) ? 1 : 0;
}

extern "C" __global__ void kernel_entry(int* arr, long long n, int* result) {
    extern __shared__ int shared[];
    const long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    const long long stride = blockDim.x * gridDim.x;

    int count = 0;
    for (long long i = tid; i < n; i += stride) {
        if (i >= 0 && i < n) { // Bounds check
            count += count_negative(arr[i]);
        }
    }

    shared[threadIdx.x] = count;
    __syncthreads();

    int offset = blockDim.x / 2;
    while (offset > 0) {
        if (threadIdx.x < offset) {
            shared[threadIdx.x] += shared[threadIdx.x + offset];
        }
        __syncthreads();
        offset /= 2;
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared[0]);
    }
}
