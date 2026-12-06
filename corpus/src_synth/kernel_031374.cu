// task: Restrict residual from fine to coarse grid (double, restriction operator, averaging)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* restrict_fine, double* restrict_coarse, int num_fine_cells, int num_coarse_cells) {
    int fine_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (fine_idx >= num_fine_cells) return;

    int coarse_idx = fine_idx / 4; // Assuming each coarse cell covers 4 fine cells
    if (coarse_idx >= num_coarse_cells) return;

    double sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        int fine_offset = fine_idx + i;
        if (fine_offset >= num_fine_cells) break;
        sum += restrict_fine[fine_offset];
    }

    __syncthreads(); // Missing sync here
    restrict_coarse[coarse_idx] = sum / 4.0;
}
