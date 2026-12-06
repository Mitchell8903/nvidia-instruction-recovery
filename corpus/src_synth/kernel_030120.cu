// task: Re-index global edge IDs after compaction using CUB `inclusive_scan`
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* __restrict__ edge_ids, char* __restrict__ output, int num_edges) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_edges) return;

    // Load input data
    char current_id = edge_ids[idx];

    // Perform inclusive scan to compute prefix sum
    __shared__ char shared_data[256];
    int lane = threadIdx.x & 0x1f;
    int wid = threadIdx.x >> 5;

    shared_data[threadIdx.x] = current_id;
    if (threadIdx.x < 32) __syncthreads();

    for (int s = 1; s < 32; s <<= 1) {
        char val = (threadIdx.x >= s) ? shared_data[threadIdx.x - s] : 0;
        __syncwarp();
        shared_data[threadIdx.x] += val;
    }
    if (lane == 31) shared_data[256 + wid] = shared_data[255];

    for (int i = 1; i < 32; i <<= 1) {
        int src_idx = __shfl_xor_sync(0xffffffff, i * 32 + threadIdx.x - 1, 32);
        if (src_idx >= num_edges) continue;
        shared_data[256 + wid] += shared_data[src_idx];
    }
    output[idx] = shared_data[256 + wid];

    __syncthreads();
}
