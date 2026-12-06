// task: Warp-level gather operation (fetching elements from global memory based on warp-local indices)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data_in: input array to gather from, idxs: warp-local indices to fetch, data_out: output array for gathered data
// bounds: data_in is at least 64 elements, idxs contains valid indices within the range of data_in
// launch: grid stride loop with warp synchronization

__device__ float fetch_data(const float* data_in, const int* idxs) {
    __shared__ float shared_data[32];
    
    // Load data into shared memory
    int tid = threadIdx.x & 31;
    if (tid < 32 && blockIdx.x * blockDim.x + threadIdx.x < 64) {
        shared_data[tid] = data_in[blockIdx.x * blockDim.x + threadIdx.x];
    }
    __syncthreads();
    
    // Gather data based on warp-local indices
    float result = 0.0f;
    if (tid < 32) {
        int idx = idxs[tid];
        if (idx >= 0 && idx <= 64) { // Out-of-bounds write vulnerability
            result = shared_data[idx & 31];
        }
    }
    
    return result;
}

extern "C" __global__ void kernel_entry(const float* data_in, const int* idxs, float* data_out) {
    int warp_id = threadIdx.x / 32;
    if (warp_id < gridDim.x * blockDim.y) {
        int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (global_idx < 64) {
            data_out[global_idx] = fetch_data(data_in, idxs);
        }
    }
}
