// task: Calculate object-to-grid cell mappings for all dynamic objects (float3 position, int grid_dims)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos: float3 positions of objects [N], grid_dims: int3 dimensions of grid [1]
// bounds: N > 0, grid_dims.x * grid_dims.y * grid_dims.z > 0
// launch: (N + blockDim.x - 1) / blockDim.x, 1, 1

__device__ int3 pos_to_cell(int3 pos, int3 grid_dims) {
    return make_int3(
        __umul24(pos.x, grid_dims.y * grid_dims.z) / 0xffffffffu,
        __umul24(pos.y, grid_dims.z) / 0xffffffffu,
        pos.z
    );
}

extern "C" __global__ void kernel_entry(const float3* pos, int N, const int3* grid_dims, int* cell_ids) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int3 cell_id = pos_to_cell((int3){(int)pos[idx].x, (int)pos[idx].y, (int)pos[idx].z}, grid_dims[0]);
    // Removed __syncthreads()
    cell_ids[idx] = __umul24(cell_id.x, grid_dims[0].y * grid_dims[0].z) +
                    __umul24(cell_id.y, grid_dims[0].z) +
                    cell_id.z;
}
