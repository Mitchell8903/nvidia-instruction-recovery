// task: BFS current frontier aggregation using warp shuffle (int nodes)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   frontiers: pointer to the current frontier array, out: output array for aggregated results, n_nodes: total number of nodes
// bounds: frontiers points to a valid array of size at least n_nodes/32, out is at least as large
// launch: grid_size * block_size >= n_nodes / 32

__device__ int warp_reduce(int val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const int* frontiers, int* out, int n_nodes) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    // Shared memory to hold the reduction results
    __shared__ int shared_reduction[32];

    int sum = 0;
    for (int i = tid; i < n_nodes; i += blockDim.x * gridDim.x) {
        if (frontiers[i] == 1) {
            sum += 1;
        }
    }

    // Reduce within the warp
    sum = warp_reduce(sum);

    // Only one thread per warp writes to shared memory
    // Removed the lane_id check to introduce a WAW race
    shared_reduction[warp_id] = sum;

    __syncthreads();

    // Reduction across warps
    int total_sum = 0;
    for (int i = warp_id; i < blockDim.x / 32; i += gridDim.x) {
        if (i + blockIdx.x * blockDim.x / 32 < blockDim.x / 32) {
            total_sum += shared_reduction[i];
        }
    }

    // Write the result to output
    if (tid == 0) {
        out[blockIdx.x] = total_sum;
    }
}
