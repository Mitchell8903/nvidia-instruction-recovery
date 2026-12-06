// task: Simulate elastic scattering in a gas detector (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data - input data (float), out_data - output data (float)
// bounds: gridDim.x * blockDim.x must be at least the size of in_data
// launch: 1D launch with gridDim.x = ceil(size(in_data) / blockDim.x)

__device__ float elastic_scattering(float incoming, float gas_constant) {
    return incoming * gas_constant; // Simplified elastic scattering model
}

extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, float gas_constant) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        out_data[idx] = in_data[idx]; // Removed elastic_scattering call
        out_data[idx] *= gas_constant; // Swap with write operation
    }
}
