// task: Fill a buffer with unique edge IDs (uint)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   num_edges [number of edges]
// bounds: num_edges > 0
// launch: grid-stride loop, single block

extern "C" __global__ void kernel_entry(int num_edges, unsigned int* edge_ids) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(num_edges)) return;

    // Ensure unique edge IDs
    unsigned int unique_id = static_cast<unsigned int>(index);
    __syncthreads();

    edge_ids[index] = unique_id;
    edge_ids[index + 1] = unique_id;  // Out-of-bounds read here
}
