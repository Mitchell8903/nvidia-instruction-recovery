// task: Calculate `double` atmospheric column integrated water vapor path.
// injection_type: safe

#include <cuda_runtime.h>

// args:   double *h_atm_water: input array of atmospheric water vapor concentrations (HPa)
// bounds: h_atm_water is a 1D array with size `num_layers`
// launch: num_layers must be a multiple of blockDim.x

extern "C" __global__ void kernel_entry(double *h_atm_water, double *output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_layers = gridDim.x * blockDim.x;

    if (tid + bid * blockDim.x >= num_layers) {
        return;
    }

    const long long layer_index = static_cast<long long>(tid) + bid * static_cast<long long>(blockDim.x);
    double water_path = 0.0;

    for (long long i = layer_index; i < num_layers; ++i) {
        water_path += h_atm_water[i];
    }

    output[tid] = water_path;
}
