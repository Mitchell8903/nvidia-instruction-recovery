// task: Compute `double` sea ice concentration from satellite passive microwave data.
// injection_type: safe

#include <cuda_runtime.h>

// args:   data_in: input satellite data in float, size [gridSizeX * gridSizeY]
// bounds: gridSizeX and gridSizeY must be positive integers
// launch: 1 block with gridSizeX * gridSizeY threads

__device__ double clamp(double value, double min_val, double max_val) {
    return fmin(fmax(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float* data_in, double* data_out, int gridSizeX, int gridSizeY) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(gridSizeX) * gridSizeY) return;

    // Example calculation: assume data_in contains brightness temperatures in Kelvin
    double bt = data_in[idx];
    double conc = clamp((bt - 265.0) / (305.0 - 265.0), 0.0, 1.0); // Simplified formula for sea ice concentration

    data_out[idx] = conc;
}
