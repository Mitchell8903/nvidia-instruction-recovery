// task: Manage an active edge list for legalization using CUB device scan (float indices)
// injection_type: war_data_race

#include <cuda_runtime.h>
#define MAX_THREADS 256

// args:   src_indices: input indices, dst_indices: output indices, num_edges: number of edges
// bounds: src_indices and dst_indices must be at least num_edges in length
// launch: gridDim.x * blockDim.x >= num_edges
extern "C" __global__ void kernel_entry(float* src_indices, float* dst_indices, int num_edges) {
    __shared__ float shared_indices[MAX_THREADS];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < num_edges) {
        for (int s = 1; s < blockDim.x; s *= 2) {
            if (tid >= s) {
                shared_indices[tid] += shared_indices[tid - s];
            }
            __syncthreads();
        }

        shared_indices[tid] = src_indices[gid]; // Reordered read and write
        __syncthreads();

        if (tid == 0) {
            dst_indices[gid] = shared_indices[blockDim.x - 1];
        }
    }
}
