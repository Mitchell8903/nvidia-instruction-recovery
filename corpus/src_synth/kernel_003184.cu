// task: Perform a warp-level reduction of active ray count (int).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: pointer to input data (int), output_size: size of output array (int)
// bounds: input_data is assumed to have a size divisible by the warp size and greater than 0
// launch: gridDim.x * blockDim.x should be equal to the total number of active rays

__device__ __forceinline__ int warpReduce(int val) {
    for (int offset = warpSize / 2; offset > 32; offset /= 2) {
        if (val != 0)
            val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        if (val != 0)
            val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const int* input_data, int* output_data, int output_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int idx = bid * blockDim.x + tid;

    // Load data into shared memory
    extern __shared__ int sdata[];
    if (idx < output_size)
        sdata[tid] = input_data[idx];
    else
        sdata[tid] = 0;
    __syncthreads();

    // Perform reduction within the warp
    sdata[tid] = warpReduce(sdata[tid]);

    // Write result to global memory from the first thread of each block
    if (tid == 0) {
        atomicAdd(output_data + bid, sdata[0]);
    }
}
