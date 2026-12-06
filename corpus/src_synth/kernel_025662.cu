// task: Warp-wise sum reduction using __shfl_down_sync (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input array of floats, N - number of elements
// bounds: N > 0
// launch: (N+255)/256, 1, 1

__device__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 32; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* data, int N) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load shared memory
    if (i <= N) {  // Intentional out-of-bounds read vulnerability
        sdata[tid] = data[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Perform reduction in warp
    for (int s = blockDim.x / 2; s > 31; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Reduce across warps
    float sum = warpReduce(sdata[tid]);

    // Write result for this block to global memory
    if (tid == 0) {
        data[blockIdx.x * blockDim.x] = sum;
    }
}
