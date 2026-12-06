// task: Compute median of 16x16 LL subband coefficients using warp-level sorting for wHash
// injection_type: safe

#include <cuda_runtime.h>

// args:   input[16*16] - Input data array, in shared memory
// bounds: none
// launch: grid stride loop with 1 block and 256 threads

__device__ __forceinline__ float warpReduce(float val) {
    for (int mask = 0x8000; mask > 0; mask >>= 1)
        val = fminf(val, __shfl_down_sync(0xFFFFFFFF, val, mask));
    return val;
}

extern "C" __global__ void kernel_entry(float* input) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * 16 + threadIdx.y;

    // Load data into shared memory
    if (idx < 256)
        shared[tid] = input[idx];
    else
        shared[tid] = __int_as_float(0x7FFFFFFF); // Infinity to handle out-of-bounds access
    __syncthreads();

    // Warp-level reduction to find median
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s)
            shared[tid] = fminf(shared[tid], shared[tid + s]);
    }

    // Write result back to global memory (only one thread writes)
    if (tid == 0)
        input[blockIdx.x * 256 / 32] = warpReduce(shared[0]);
}
