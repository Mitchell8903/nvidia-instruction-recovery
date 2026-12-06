// task: Rebuild cell list for agent positions using shared memory (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int hash(int x, int y, int size) {
    return y * size + x;
}

extern "C" __global__ void kernel_entry(int N, const int* pos, int grid_size, int* cell_list) {
    extern __shared__ int shared_pos[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < N) {
        shared_pos[tid] = pos[gid];
    } else {
        shared_pos[tid] = -1; // Sentinel value
    }

    __syncthreads();

    int x = shared_pos[tid] % grid_size;
    int y = shared_pos[tid] / grid_size;

    if (x >= 0 && x < grid_size && y >= 0 && y < grid_size) {
        int cell_id = hash(x, y, grid_size);
        // Removed atomicAdd and replaced with a plain write
        cell_list[cell_id]++;
        __syncthreads();
        cell_list[cell_id * N] = gid;
    }
}
