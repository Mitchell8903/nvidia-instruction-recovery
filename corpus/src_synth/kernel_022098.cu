// task: Evaluate fitness of double chromosomes for pathfinding, minimizing path length.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double* chroms - input chromosome data
//         int* paths - output path data
//         float* dists - output distance data
// bounds: chroms has n chromosomes of length m, paths and dists have space for n floats
// launch: (n, 1) grid with (m, 1) blocks

extern "C" __global__ void kernel_entry(double* chroms, int* paths, float* dists) {
    const long long n = gridDim.x;
    const long long m = blockDim.x;

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        double path_len = 0.0;
        for (int i = 1; i < m; ++i) {
            int prev_idx = static_cast<int>(chroms[idx * m + i - 1]);
            int curr_idx = static_cast<int>(chroms[idx * m + i]);
            if (prev_idx >= 0 && prev_idx < m && curr_idx >= 0 && curr_idx < m) {
                path_len += abs(curr_idx - prev_idx);
            }
        }
        dists[idx] = path_len;
    }

    __syncthreads(); // Introduce barrier divergence
}
