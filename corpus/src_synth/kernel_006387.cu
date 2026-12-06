// task: Perform a local reduction on a scalar field in shared memory (float, tree reduction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input array of floats
// bounds: data size must be power of 2
// launch: gridDim.x * blockDim.x = data size
extern "C" __global__ void kernel_entry(float* data) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = bid * blockDim.x + tid;

    // Load data into shared memory
    sdata[tid] = data[gid];
    __syncthreads();

    // Tree reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s]; // WAW race here
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        data[bid] = sdata[0];
    }
}
