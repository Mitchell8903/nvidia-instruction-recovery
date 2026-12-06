// task: Compute cell occupancy for uniform grid (float3 positions, int3 grid_dim, int cell_id atomic increment)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos - array of float3 positions
//         grid_dim - dimensions of the grid as int3
//         cell_id - pointer to atomic cell ID for occupancy counting
// bounds: pos is a valid pointer, grid_dim.x, grid_dim.y, grid_dim.z > 0
// launch: (grid_dim.x * grid_dim.y * grid_dim.z) threads, 1 block

__device__ int3 index_to_cell(float3 pos, float cell_size) {
    return make_int3(
        __float2int_rz(pos.x / cell_size),
        __float2int_rz(pos.y / cell_size),
        __float2int_rz(pos.z / cell_size)
    );
}

extern "C" __global__ void kernel_entry(float3* pos, int3 grid_dim, int* cell_id) {
    const float cell_size = 1.0f / __float2int_rz(grid_dim.x);
    int3 cell_idx = index_to_cell(pos[threadIdx.x], cell_size);

    if (cell_idx.x >= grid_dim.x || cell_idx.y >= grid_dim.y || cell_idx.z >= grid_dim.z) {
        return;
    }

    // Injected WAW data race vulnerability
    *(cell_id + (cell_idx.x * grid_dim.y * grid_dim.z) + (cell_idx.y * grid_dim.z) + cell_idx.z) = 1;
}
