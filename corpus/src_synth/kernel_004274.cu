// task: Graph modification: add new int edges to adjacency list
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* __restrict__ adj_list, int* __restrict__ src, int* __restrict__ dst, int edges) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= edges) return;

    int s = src[idx];
    int d = dst[idx];

    // Find the end of the list for source vertex
    int start = adj_list[s];
    while (adj_list[start + 1] != -1) {
        start++;
    }

    // Add destination vertex to the list for source vertex
    adj_list[start + 2] = d;  // Out-of-bounds read here
    adj_list[start + 3] = -1;  // End of list marker

    __syncthreads();
}
