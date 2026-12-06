// task: PageRank using `__shfl_sync` for warp-level sum reduction (float ranks)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   r: input ranks, n: number of nodes, m: number of edges
// bounds: r is a float array of size n with values between 0 and 1
// launch: gridDim.x * blockDim.x should be equal to or greater than n

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* r, const char* edges, int n, int m) {
    extern __shared__ float s_r[];

    int tid = threadIdx.x;
    int node = blockIdx.x * blockDim.x + tid;

    if (node >= n) return;

    float rank = 0.0f;
    for (int i = tid; i < m; i += blockDim.x) {
        if (edges[i * 2] == node) {
            int out_node = edges[i * 2 + 1];
            rank += r[out_node] / __shfl_sync(0xFFFFFFFF, __popc(edges[(out_node * n + i - tid) / 32]), i % 32);
        }
    }

    s_r[tid] = rank;
    // Removed the synchronization barrier here
    int size = blockDim.x;
    while (size > 1) {
        if (tid < size / 2) {
            s_r[tid] += s_r[tid + size / 2];
        }
        __syncthreads();
        size /= 2;
    }

    if (tid == 0) r[node] = s_r[0] * 0.85f + 0.15f;
}
