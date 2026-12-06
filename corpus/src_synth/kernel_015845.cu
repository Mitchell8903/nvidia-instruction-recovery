// task: Interpolate `double` atmospheric temperature to 2-meter height.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   temp1 (double): temperature at ground level
// bounds: gridIdx >= 0, blockIdx.x * blockDim.x + threadIdx.x >= 0
// launch: 1 block per thread

extern "C" __global__ void kernel_entry(double* output, double temp1) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx > gridDim.x * blockDim.x - 1) return;

    // Interpolate temperature at 2-meter height
    double temp2m = temp1 * (1.0 + (2.0 / 540.0)); // Simplified interpolation formula

    output[idx] = temp2m; // Vulnerable: non-atomic write without serialization
}
