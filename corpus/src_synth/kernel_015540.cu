// task: Evaluate atmospheric longwave cooling rates from `float` carbon dioxide.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* co2_levels, float* cooling_rates, int n_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n_points) {  // Change this to introduce out-of-bounds read
        // Example computation: simple linear relationship for demonstration
        // In practice, this would involve complex atmospheric physics formulas.
        cooling_rates[idx] = co2_levels[idx] * 0.1f;
    }
}
