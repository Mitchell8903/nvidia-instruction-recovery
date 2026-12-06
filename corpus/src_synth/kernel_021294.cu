// task: Find global best position using warp-level float reduction
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: array of floats, N: number of elements in the array
// bounds: N > 0
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* input, int N) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with bounds check
    if (i < N) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0f; // default value for out-of-bounds indices
    }
    __syncthreads();

    // Warp-level reduction
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Final reduction within warp
    if (tid < 32) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            if (tid < offset) {
                sdata[tid] += sdata[tid + offset];
            }
            __syncthreads();
        }

        // Write result for this block to global memory
        if (tid == 0) {
            input[blockIdx.x] = sdata[0];
        }
    }
}
