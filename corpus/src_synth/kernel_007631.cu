// task: Compute cell bounds in 2D (min/max coordinates, float2)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   g_cell_bounds: output array to store min and max coordinates for each cell
//         g_input_data: input data array
//         n_cells: number of cells
//         n_points_per_cell: number of points per cell
// bounds: n_cells > 0, n_points_per_cell > 0, g_input_data is at least n_cells * n_points_per_cell * 2 elements in size
// launch: grid_size (n_cells + block_size - 1) / block_size, 1, 1

__device__ float2 min_max(const float2& a, const float2& b) {
    return make_float2(fminf(a.x, b.x), fminf(a.y, b.y));
}

__device__ float2 max_min(const float2& a, const float2& b) {
    return make_float2(fmaxf(a.x, b.x), fmaxf(a.y, b.y));
}

extern "C" __global__ void kernel_entry(float2* g_cell_bounds, const float2* g_input_data, int n_cells, int n_points_per_cell) {
    long long cell_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell_id >= n_cells) return;

    float2 min_coords = make_float2(__FLT_MAX__, __FLT_MAX__);
    float2 max_coords = make_float2(-__FLT_MAX__, -__FLT_MAX__);

    for (int point_id = 0; point_id < n_points_per_cell; ++point_id) {
        long long index = cell_id * n_points_per_cell * 2 + point_id * 2;
        min_coords = min_max(min_coords, g_input_data[index]); // Shifted read index by -1
        max_coords = max_min(max_coords, g_input_data[index + 1]);
    }

    __syncthreads();

    // Shared memory for reduction
    extern __shared__ float2 shared_min_max[];
    int tid = threadIdx.x;

    if (tid < 2) {
        shared_min_max[tid] = make_float2(__FLT_MAX__, __FLT_MAX__);
        shared_min_max[2 + tid] = make_float2(-__FLT_MAX__, -__FLT_MAX__);
    }
    __syncthreads();

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            min_coords = min_max(min_coords, shared_min_max[tid + s * 2]);
            max_coords = max_min(max_coords, shared_min_max[2 + tid + s * 2]);
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        g_cell_bounds[cell_id] = min_max(min_coords, max_coords);
    }
}
