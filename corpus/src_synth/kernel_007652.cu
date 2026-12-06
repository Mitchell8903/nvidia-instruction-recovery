// task: Calculate density contribution with `double` precision masses (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   mass - double pointer to masses array
// bounds: grid and block sizes must be positive, indices within bounds of mass array
// launch: gridDim.x * blockDim.x >= size of mass array

extern "C" __global__ void kernel_entry(double* mass) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x || idx < 0) return;

    double local_mass = 0.0;
    for (long long i = 0; i < gridDim.x * blockDim.x; ++i) {
        if (i != idx) {
            double diff = mass[idx] - mass[i];
            if (diff > 0.0) {
                local_mass += diff;
            }
        }
    }

    // Removed __syncthreads() causing raw_data_race
    // __syncthreads();

    // Optionally, accumulate results back to global memory
}
