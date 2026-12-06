// task: Graph coarsening: heavy-edge matching (int match_id)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* edge_weights, int* matched_ids, int num_edges, int match_id) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_edges) return;

    // Bounds check
    if (edge_weights[idx] > 0 && matched_ids[idx] == -1) {
        for (int i = idx + 1; i <= num_edges; ++i) { // Change this line to introduce OOB read
            if (edge_weights[i] > 0 && matched_ids[i] == -1 && edge_weights[idx] == edge_weights[i]) {
                __syncthreads();
                if (matched_ids[idx] == -1) {
                    matched_ids[idx] = match_id;
                    matched_ids[i] = match_id;
                }
                __syncthreads();
            }
        }
    }
}
