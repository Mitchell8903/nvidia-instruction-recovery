// task: Parallel reduction (max) for large float array using warp primitives (__shfl_down_sync) (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_in: input float array, n: size of the array
// bounds: n > 0, n is a power of two
// launch: grid size (1), block size (32)

__device__ float warpReduceMax(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    return val;
}

extern "C" __global__ void kernel_entry(float* d_in, float* d_out) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    // Load data into shared memory
    extern __shared__ float sdata[];
    sdata[tid] = (idx < gridDim.x * blockDim.x) ? d_in[idx] : 0.0f;
    if (tid < 16) { __syncthreads(); }  // Divergent barrier

    // Perform reduction within warp
    float max_val = warpReduceMax(sdata[tid]);

    // Write result to global memory from first thread of block
    if (tid == 0)
        d_out[blockIdx.x] = max_val;
}
