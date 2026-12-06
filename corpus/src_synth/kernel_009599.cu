// task: Calculate fragment ion mass tolerance for high-resolution data (double, PPM to absolute)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   m0 - Molecular weight of the molecule (double)
//         ppm_tolerance - Tolerance in PPM (double)
// bounds: None
// launch: Grid-stride loop, no shared memory, bounds-checking only
extern "C" __global__ void kernel_entry(double* output, double m0, double ppm_tolerance) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double mass_tolerance = m0 * ppm_tolerance / 1e6;
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output[idx] = mass_tolerance;
}
