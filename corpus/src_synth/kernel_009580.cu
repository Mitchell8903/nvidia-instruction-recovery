// task: Align MS data from different instruments (double, empirical mass calibration)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ms_data: Pointer to array of double precision masses from multiple instruments.
// bounds: ms_data is a valid pointer with length >= block_size * grid_size.
// launch: Each thread processes one mass value, requires at least one thread per mass.

__device__ double apply_calibration(double raw_mass, double calibration_factor) {
    return raw_mass * calibration_factor;
}

extern "C" __global__ void kernel_entry(double* ms_data, const double* calibration_factors, int num_instruments) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_instruments) return;

    double raw_mass = ms_data[idx];
    double calibration_factor = calibration_factors[idx % num_instruments];

    double calibrated_mass = apply_calibration(raw_mass, calibration_factor);

    // Removed __syncthreads() to introduce WAR race
    ms_data[idx] = calibrated_mass;
}
