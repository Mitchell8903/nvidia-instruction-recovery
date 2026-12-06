// task: Evaluate pseudo-relative permeability (double, using field-scale data fitting)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   k0 - baseline permeability (double)
// bounds: k0 > 0
// launch: threads = 1; blocks = any positive integer
extern "C" __global__ void kernel_entry(double* permeability, double* field_data, int num_points, double k0) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    // Example operation: pseudo-relative permeability calculation
    double relative_permeability = 1.0 / (1.0 + field_data[idx] / k0);

    __syncthreads();

    permeability[idx + 1] = relative_permeability;  // Out-of-bounds write
}
