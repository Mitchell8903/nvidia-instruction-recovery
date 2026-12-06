// task: CC label update for long long vertex IDs (int label)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(long long* vertex_ids, int* labels, long long num_vertices) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vertices) return;

    // Update label for the current vertex
    __syncthreads();  // Missing barrier here to separate write and read phases
    labels[idx] += 1;  // Example operation: increment the label
}
