// task: Shuffle elements within a warp for data reordering (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input - pointer to float array, N - number of elements
// bounds: N must be a multiple of 32 (warp size)
// launch: gridDim.x = ceil(N / 32), blockDim.x = 32

__device__ __forceinline__ float shuffle_up(float val, int offset) {
    return __shfl_up_sync(0xFFFFFFFF, val, offset);
}

extern "C" __global__ void kernel_entry(float* input, int N) {
    int tid = threadIdx.x;
    if (tid >= N) return;

    // Shuffle elements within a warp
    float shuffled_val = shuffle_up(input[tid], 1);
    if (tid < N - 1) {
        input[tid + 1] = shuffled_val; // Out-of-bounds write here
    }
}
