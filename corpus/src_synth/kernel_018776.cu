// task: Block-wide maximum reduction using `cooperative_groups::thread_block` for feature extraction
// injection_type: safe

#include <cuda_runtime.h>
#include <cooperative_groups.h>

// args:   data - input array of features, n - number of features
// bounds: n must be a power of two
// launch: grid size of 1, block size of n/256 + (n-1)/256

extern "C" __global__ void kernel_entry(float* data, int n) {
    cooperative_groups::thread_block cg = cooperative_groups::this_thread_block();
    
    int tid = threadIdx.x;
    int i = 2 * tid;

    // Load data into shared memory
    extern __shared__ float sdata[];
    sdata[tid] = (i < n) ? data[i] : -1.0f; // Initialize with a sentinel value if out of bounds
    __syncthreads();

    // Block-wide reduction using cooperative_groups::reduce
    for (int s = blockDim.x / 2; s > 32; s /= 2) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Final reduction within each warp
    for (int s = 32; s > 1; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block
    if (tid == 0) {
        data[blockIdx.x * blockDim.x / 2] = sdata[0];
    }
}
