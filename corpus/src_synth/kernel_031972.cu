// task: Update vehicle states using warp-level prefix sums for cumulative distance (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   states_ptr - pointer to vehicle state array, each state is a float,
//         count - number of vehicle states in the array
// bounds: states_ptr must be valid for [0, count)
// launch: grid size should be large enough to cover all blocks, block size 32 recommended

extern "C" __global__ void kernel_entry(float* states_ptr, int count) {
    extern __shared__ float sdata[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gidx = bid * blockDim.x + tid;

    if (gidx < count) {
        sdata[tid] = states_ptr[gidx];
    } else {
        sdata[tid] = 0.0f; // Initialize to zero for out-of-bounds indices
    }

    __syncthreads(); // Move the barrier inside an if block that depends on tid
    if (tid < 16) { 
        __syncthreads();
    } 

    // Warp-level prefix sum
    int offset = blockDim.x / 2;
    while (offset > 0) {
        if (tid < offset) {
            sdata[tid] += sdata[tid + offset];
        }
        __syncthreads();
        offset >>= 1;
    }

    if (tid == 0) {
        states_ptr[gidx] = sdata[0]; // Store the prefix sum in the original array
    }
}
