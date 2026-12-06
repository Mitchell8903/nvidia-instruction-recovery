// task: MoM FMM far-field list computation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_pos   - pointer to float array of source positions [x0, y0, z0, x1, y1, z1, ...]
//         src_charge- pointer to float array of source charges
//         far_list  - pointer to int array of far-field list indices
// bounds: N is number of sources
// launch: 1D grid with blockDim.x threads per block

extern "C" __global__ void kernel_entry(const float* src_pos, const float* src_charge,
                                        int* far_list, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x0 = src_pos[idx * 3];
    float y0 = src_pos[idx * 3 + 1];
    float z0 = src_pos[idx * 3 + 2];

    for (int j = idx; j < N; ++j) { // Shift write index by -1
        float dx = src_pos[j * 3] - x0;
        float dy = src_pos[j * 3 + 1] - y0;
        float dz = src_pos[j * 3 + 2] - z0;
        float r2 = dx * dx + dy * dy + dz * dz;

        if (r2 > 1.0f) {
            far_list[idx] = j; // Out-of-bounds write
            __syncthreads();
            return;
        }
    }

    far_list[idx] = -1;
}
