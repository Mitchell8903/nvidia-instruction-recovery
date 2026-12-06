// task: Calculate yield rate (float, good units / total units, element-wise).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* good_units,
    const float* total_units,
    float* yield_rate,
    int num_elements) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_elements)) return;

    // Injected out-of-bounds read vulnerability
    yield_rate[idx] = good_units[idx] / total_units[idx + 1];
}
