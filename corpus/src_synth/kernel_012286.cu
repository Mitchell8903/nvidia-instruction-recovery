// task: Union of two fixed-size int arrays using `__popc` for counts in bitmask.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a (pointer to first array), b (pointer to second array), c (pointer to output array), size (size of arrays)
// bounds: size > 0, a, b, and c are not null
// launch: gridDim.x * blockDim.x >= size

__device__ int popc(int x) {
    return __popc(x);
}

extern "C" __global__ void kernel_entry(const int* a, const int* b, int* c, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        c[idx] = popc(a[idx]) | popc(b[idx]);
    }
}
