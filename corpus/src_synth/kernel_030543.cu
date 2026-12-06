// task: CEM update fields based on permittivity (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_cem:  pointer to the CEM data
//         d_perm: pointer to the permittivity data
//         n_x:    number of elements in x dimension
//         n_y:    number of elements in y dimension
//         n_z:    number of elements in z dimension
// bounds: Assumes valid pointers and dimensions.
// launch: Compatible with any grid/block size that fits the data.

__device__ void update_cem(float* d_cem, float* d_perm, int n_x, int n_y, int n_z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n_x * n_y * n_z)) return;

    int x = static_cast<int>(idx % n_x);
    int y = static_cast<int>((idx / n_x) % n_y);
    int z = static_cast<int>(idx / (n_x * n_y));

    d_cem[idx] *= d_perm[idx];  // Removed __syncthreads()
}

extern "C" __global__ void kernel_entry(float* d_cem, float* d_perm, int n_x, int n_y, int n_z) {
    update_cem(d_cem, d_perm, n_x, n_y, n_z);
}
