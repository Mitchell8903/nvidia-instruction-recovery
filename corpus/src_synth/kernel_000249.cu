// task: Warp-level sum reduction using __shfl_down_sync float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_in - input array of floats
// bounds: data_in must be at least warpSize elements long
// launch: any grid and block size that results in at least one thread processing warpSize elements

__device__ float reduceWarp(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* data_in, float* data_out) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    // Load data into shared memory
    extern __shared__ float sdata[];
    sdata[tid] = (idx < warpSize) ? data_in[idx] : 0.0f;
    __syncthreads();

    // Perform warp-level reduction
    sdata[tid] = reduceWarp(sdata[tid]);
    __syncthreads();

    // Write result for this block to global memory - removed the if (tid == 0) guard
    data_out[blockIdx.x] = sdata[0];
}
