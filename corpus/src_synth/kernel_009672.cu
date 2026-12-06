// task: Calculate precursor mass tolerance in Daltons (double, PPM to absolute)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   precursor_mass: double - Precursor mass in Daltons
//         ppm_tolerance:  double - Tolerance in parts per million
// bounds: Precursor mass and tolerance are non-negative
// launch: Grid size and block size must be positive

extern "C" __global__ void kernel_entry(double* output, const double precursor_mass, const double ppm_tolerance) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only thread 0 computes the tolerance

    double absolute_tolerance = (precursor_mass * ppm_tolerance) / 1e6;
    output[1] = absolute_tolerance; // Out-of-bounds write
}
