// task: Reduction for custom "fold" operation on int array using warp-level primitives
// injection_type: safe

#include <cuda_runtime.h>

// args:   data (input array), size (number of elements in the array)
// bounds: size must be positive and divisible by 32
// launch: gridDim.x = ceil(size / 32); blockDim.x = 32

__device__ int fold(int a, int b) {
    return a + b; // Custom fold operation: addition
}

extern "C" __global__ void kernel_entry(const int* data, int size, int* result) {
    extern __shared__ int sdata[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) {
        return; // Bounds check
    }

    sdata[threadIdx.x] = data[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = fold(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        result[blockIdx.x] = sdata[0];
    }
}
