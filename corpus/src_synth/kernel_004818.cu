// task: Warp-level linear search `int` array for first occurrence using `__shfl_sync`
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input int array; n - number of elements in arr
// bounds: n > 0, arr is valid on device
// launch: grid-stride, min blockDim.x = warpSize

extern "C" __global__ void kernel_entry(const int* arr, const int n, int* result) {
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid / warpSize;

    int idx = (wid * blockDim.x + tid);
    if (idx >= n) return;

    int val = arr[idx];
    int found = 0;

    // Warp-level linear search
    for (int i = 0; i < warpSize; ++i) {
        int value = __shfl_sync(0xFFFFFFFF, val, i);
        if (value == arr[idx] && !found) {
            result[wid] = idx;
            found = 1;
        }
    }

    // Ensure all threads write their result
    if (tid < warpSize / 2) { // Introduce barrier divergence
        __syncthreads();
    }

    // Only one thread per warp writes the result to global memory
    if (!tid % warpSize) {
        atomicMin(result, result[wid]);
    }
}
