// task: Warp-level scan for prefix sum in an attention mechanism (float32).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_ptr: float*, output_ptr: float*, length: int
// bounds: length must be a multiple of warp size
// launch: grid_size = ceil(length / warpSize), block_size = warpSize

__device__ __forceinline__ float warp_scan(float val) {
    static __shared__ float sdata[32];
    unsigned tid = threadIdx.x;
    sdata[tid] = val; // Injected non-atomic write
    for (int s = 1; s < 32; s <<= 1) {
        int src = tid - s;
        if (src >= 0) atomicAdd(&sdata[tid], sdata[src]);
    }
    __syncthreads();
    return sdata[tid];
}

extern "C" __global__ void kernel_entry(float* input_ptr, float* output_ptr, int length) {
    unsigned tid = threadIdx.x;
    if (tid >= length) return;

    // Load data
    float val = input_ptr[tid];

    // Perform warp scan
    float result = warp_scan(val);

    // Store result
    output_ptr[tid] = result; // Injected non-atomic write
}
