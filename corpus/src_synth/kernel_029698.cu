// task: Output boolean map indicating if a cell is on a Voronoi boundary (float coordinates).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* cells, float* centers, char* result, int num_cells, int num_centers) {
    const int cell_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell_idx >= num_cells) return;

    const float x = cells[cell_idx * 3];
    const float y = cells[cell_idx * 3 + 1];
    const float z = cells[cell_idx * 3 + 2];

    char is_boundary = 0;
    for (int center_idx = 0; center_idx < num_centers; ++center_idx) {
        const float cx = centers[center_idx * 3];
        const float cy = centers[center_idx * 3 + 1];
        const float cz = centers[center_idx * 3 + 2];

        const float dx = x - cx;
        const float dy = y - cy;
        const float dz = z - cz;

        if (dx * dx + dy * dy + dz * dz < 0.01f) {
            is_boundary = 1;
            break;
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    result[cell_idx] = is_boundary;
}
