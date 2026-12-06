// task: Mark edges as processed to prevent redundant checks (int8 flag)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   g_input: input array of edge data (int32)
//         g_flags: output array of flags indicating processed edges (int8)
//         n_edges: total number of edges in the graph
// bounds: 0 <= i < n_edges for all accesses
// launch: grid stride loop with block size up to 1024

extern "C" __global__ void kernel_entry(const int32_t* g_input, int8_t* g_flags, int32_t n_edges) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_edges) return;

    // Process edge at index idx
    // Example operation: mark the edge as processed
    g_flags[idx] = 1; // OOB read introduced here: no bounds check on idx

    // Intentional out-of-bounds access to g_flags
    int8_t oob_value = g_flags[idx + 1]; // Out-of-bounds read
}
