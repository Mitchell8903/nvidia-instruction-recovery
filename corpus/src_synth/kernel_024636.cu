// task: Clip gradient values by L2 norm for double.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* g_output, const double* g_input, int n_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds guard on store
    // if (idx >= n_elements) return;

    double value = g_input[idx];
    double norm = sqrt(value * value);
    
    if (norm > 1.0) {
        g_output[idx] = value / norm; // Shift write index by +1
        // g_output[idx + 1] = value / norm;
    } else {
        g_output[idx] = value;
    }
}
