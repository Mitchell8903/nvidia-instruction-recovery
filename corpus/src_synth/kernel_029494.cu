// task: Identify overlapping mesh regions based on a spatial hash grid (int region IDs)
// injection_type: waw_data_race

// args:   int* input_positions, int num_points, int* output_regions, float cell_size
// bounds: num_points > 0, cell_size > 0
// launch: grid size (1, 1, 1), block size (block_x, 1, 1), where block_x <= num_points

#include <cuda_runtime.h>

__device__ int hash(int x, float cell_size) {
    return static_cast<int>(x / cell_size);
}

extern "C" __global__ void kernel_entry(const int* input_positions, const int num_points, int* output_regions, const float cell_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    int x = input_positions[idx];
    int hash_x = hash(x, cell_size);
    int region_id = hash_x % 1024; // Simplified for example purposes

    __syncthreads();

    output_regions[0] = region_id; // WAW data race vulnerability
}
