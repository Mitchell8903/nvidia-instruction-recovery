// task: Warp-level scan for accumulating joint angle changes over time (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: pointer to input angles, n_angles: number of angles
// bounds: n_angles is a positive integer
// launch: 1D grid and block size must be powers of two

__device__ float warp_scan(float* data, int tid, int n_angles) {
    __shared__ float s_data[32];
    
    // Load data into shared memory
    if (tid < n_angles) {
        s_data[tid] = data[tid];
    } else {
        s_data[tid] = 0.0f;
    }
    __syncthreads();

    // Warp-level scan
    for (int offset = 1; offset < 32; offset *= 2) {
        float temp = s_data[tid + offset];
        if (tid >= n_angles - offset) break; // Divergent branch
        __syncthreads();
        s_data[tid] += temp;
        __syncthreads();
    }

    return s_data[tid];
}

extern "C" __global__ void kernel_entry(float* data, int n_angles) {
    int tid = threadIdx.x;
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = tid / 32;

    // Warp-level scan to accumulate joint angle changes
    float result = warp_scan(data, tid, n_angles);

    // Store the result back to global memory if in the first block and warp
    if (bid == 0 && warp_id == 0) {
        data[tid] = result;
    }
}
