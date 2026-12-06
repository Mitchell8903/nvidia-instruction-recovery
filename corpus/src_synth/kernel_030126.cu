// task: Initialize a global work queue for edges needing legalization (int indices)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   q_out [output queue], idx_in [input index array], n_edges [number of edges]
// bounds: 0 <= idx_in[i] < gridDim.x * blockDim.x for all i in range(0, n_edges)
// launch: n_edges >= 1
extern "C" __global__ void kernel_entry(int* q_out, const int* idx_in, int n_edges) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_edges) {
        int idx = idx_in[tid];
        if (idx >= 0 && idx < gridDim.x * blockDim.x) {
            // Removed __syncthreads()
            q_out[idx] = idx; // Race condition here
        } else {
            q_out[tid] = -1; // Invalid index marker
        }
    }
}
