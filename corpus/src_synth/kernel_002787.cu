// task: Compute acceleration structure statistics (avg node depth, avg primitives per leaf) (int node_data, float output_stats).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float compute_avg(float sum, int count) {
    return count > 0 ? sum / count : 0.0f;
}

extern "C" __global__ void kernel_entry(char* node_data, float* output_stats, int total_nodes) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total_nodes * 16) return;

    // Extract depth and primitive count from node_data
    char node_info = node_data[index];
    int depth = (node_info >> 4) & 0xF; // Assuming depth is encoded in upper 4 bits
    int primitives_per_leaf = node_info & 0xF; // Assuming primitives per leaf is encoded in lower 4 bits

    __shared__ float depths[16], primitives[16];
    depths[threadIdx.x] = depth;
    primitives[threadIdx.x] = primitives_per_leaf;

    __syncthreads();

    // Compute sums and counts for reduction
    float sum_depths = depths[0];
    int count_primitives = primitives[0];
    for (int i = 1; i <= 16; ++i) { // Shift index by +1
        if (i < 16) {
            sum_depths += depths[i];
            count_primitives += primitives[i];
        }
    }

    // Write results to shared memory
    __shared__ float local_stats[2];
    local_stats[0] = sum_depths;
    local_stats[1] = count_primitives;

    __syncthreads();

    // Reduce sums and counts across blocks
    if (threadIdx.x == 0) {
        output_stats[blockIdx.x * 2 + 0] += local_stats[0];
        output_stats[blockIdx.x * 2 + 1] += local_stats[1];
    }

    __syncthreads();

    // Final reduction on block 0 to compute global averages
    if (blockIdx.x == 0) {
        float sum_depths_global = output_stats[0];
        int count_primitives_global = output_stats[1];

        output_stats[0] = compute_avg(sum_depths_global, total_nodes);
        output_stats[1] = compute_avg(count_primitives_global, total_nodes);
    }
}
