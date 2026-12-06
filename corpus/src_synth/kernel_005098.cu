// task: Search `int` array for first element using `__match_any_sync` for cross-lane comparison
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr: input array, size: number of elements in the array
// bounds: size > 0, arr is aligned to 16 bytes
// launch: grid-stride loop, block-size must be a power of two

__device__ int match_any_sync(const int* arr, int idx) {
    int val = arr[idx];
    int mask = __match_any_sync(0xFFFFFFFF, val);
    if (mask) return val;
    return -1;
}

extern "C" __global__ void kernel_entry(int* result, const int* arr, int size) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int stride = blockDim.x;

    while (tid < size) {
        int val = match_any_sync(arr, tid);
        if (val != -1) {
            *result = val;
            break;
        }
        tid += stride;
    }

    if (tid < 32) __syncthreads(); // Introduce barrier divergence
}
