// task: PageRank update using warp-level reduction for contributions (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *pagerank_in, float *pagerank_out, float damping_factor, int num_nodes
// bounds: 0 <= i < num_nodes, 0 <= j < num_nodes
// launch: grid-stride loop, blockDim.x = warp size (32), blockIdx.x and threadIdx.x

__device__ __forceinline__ float reduce_warp(float *shared_mem, int tid) {
    shared_mem[tid] = __shfl_xor_sync(0xFFFFFFFF, shared_mem[tid], 16);
    if (tid < 8) {
        shared_mem[tid] += __shfl_xor_sync(0xFFFFFFFF, shared_mem[tid], 8);
        if (tid < 4) {
            shared_mem[tid] += __shfl_xor_sync(0xFFFFFFFF, shared_mem[tid], 4);
            if (tid < 2) {
                shared_mem[tid] += __shfl_xor_sync(0xFFFFFFFF, shared_mem[tid], 2);
                if (tid == 0) {
                    shared_mem[tid] += __shfl_xor_sync(0xFFFFFFFF, shared_mem[tid], 1);
                }
            }
        }
    }
    return shared_mem[0];
}

extern "C" __global__ void kernel_entry(float *pagerank_in, float *pagerank_out, float damping_factor, int num_nodes) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    if (i >= num_nodes) return;

    float sum = 0.0f;
    for (int j = 0; j < num_nodes; ++j) {
        // Assuming sparse matrix in CSR format
        // sum += pagerank_in[j] * transition_matrix[j][i];
        // For simplicity, we assume a dense matrix here
        sum += pagerank_in[j];
    }

    __shared__ float shared_sum[32];
    if (tid < num_nodes) {
        shared_sum[tid] = damping_factor * sum / num_nodes;
    }
    __syncthreads();

    float result = reduce_warp(shared_sum, tid);
    pagerank_out[i] = result; // WAW data race: multiple threads write to the same memory address
}
