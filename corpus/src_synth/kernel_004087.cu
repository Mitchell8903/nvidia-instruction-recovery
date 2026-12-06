// task: Closeness Centrality for int node IDs and float path sums
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   node_ids: input array of node IDs, length N
//         path_sums: output array of path sums, length N
// bounds: N > 0, all node IDs in [0, N-1]
// launch: grid-stride loop over nodes

extern "C" __global__ void kernel_entry(const int* node_ids, float* path_sums, int N) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    long long idx = static_cast<long long>(node_ids[tid]);
    if (idx < 0 || idx >= N) return; // Bounds check

    __shared__ float shared_sum;
    if (threadIdx.x == 0) {
        shared_sum = 0.0f;
    }
    __syncthreads();

    // Update path sum
    atomicAdd(&path_sums[tid + 1], shared_sum); // Out-of-bounds write

    // Ensure all threads have updated before reading back
    __syncthreads();
}
