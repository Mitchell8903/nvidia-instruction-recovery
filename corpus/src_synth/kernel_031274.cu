// task: Update rock compressibility factor (double, non-linear function evaluation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rock_data (input float*), n_rocks (int), compressibility_factor (output double*)
// bounds: n_rocks > 0
// launch: grid size must be >= n_rocks, block size must be >= 1

__device__ double compute_compressibility(double pressure, double volume) {
    // Non-linear function for compressibility factor
    return 1.0 / (volume * (1.0 - pressure / 5000.0));
}

extern "C" __global__ void kernel_entry(float* rock_data, int n_rocks, double* compressibility_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_rocks) {
        float pressure = rock_data[idx * 2];
        float volume = rock_data[idx * 2 + 1];
        compressibility_factor[idx] = compute_compressibility(pressure, volume);
    }
}
