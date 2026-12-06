// task: Compute effective absolute permeability for upscaling (double, harmonic average per coarse block)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   coarse_data - pointer to coarse block data (double*), 
//         fine_data - pointer to fine block data (double*),
//         num_coarse - number of coarse blocks (int),
//         num_fine_per_coarse - number of fine elements per coarse element (int)
// bounds: num_coarse > 0, num_fine_per_coarse > 0
// launch: gridDim.x * blockDim.x >= num_coarse

extern "C" __global__ void kernel_entry(double* coarse_data, double* fine_data, int num_coarse, int num_fine_per_coarse) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_coarse) {
        double sum_inv_perm = 0.0;
        for (int i = 0; i < num_fine_per_coarse; ++i) {
            sum_inv_perm += 1.0 / fine_data[idx * num_fine_per_coarse + i];
        }
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
        coarse_data[idx] = 1.0 / sum_inv_perm;
    }
}
