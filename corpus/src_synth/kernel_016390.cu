// task: Accumulate global sum of agent property in a specific region (atomic float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   agent_property: [float] - Property of each agent
//         grid_size:    [int] - Size of the 2D grid
//         region_x1:    [int] - X start coordinate of the region (inclusive)
//         region_y1:    [int] - Y start coordinate of the region (inclusive)
//         region_x2:    [int] - X end coordinate of the region (exclusive)
//         region_y2:    [int] - Y end coordinate of the region (exclusive)
// bounds: grid_size is a positive integer
// launch: grid_size * grid_size threads, 1 block

extern "C" __global__ void kernel_entry(float* agent_property, int grid_size, int region_x1, int region_y1, int region_x2, int region_y2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long x = idx % grid_size;
    long long y = idx / grid_size;

    if (x >= region_x1 && x < region_x2 && y >= region_y1 && y < region_y2) {
        __shared__ float shared_sum[16];
        int tid = threadIdx.x % 16;
        int bid = blockIdx.x * blockDim.x / 16;

        shared_sum[tid] = agent_property[idx]; // Read
        // __syncthreads(); // Missing barrier here
        for (int s = 8; s > 0; s >>= 1) {
            if (tid < s) {
                shared_sum[tid] += shared_sum[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            atomicAdd(&agent_property[bid], shared_sum[0]);
        }
    }
}
