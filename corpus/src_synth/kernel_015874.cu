// task: Calculate `double` atmospheric column total energy.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input data array of doubles
// bounds: in_data is a valid pointer to a 1D array with at least size *blockDim.x * gridDim.x
// launch: 1D block and grid configurations are arbitrary

__device__ double calculate_column_energy(double* in_data, int idx) {
    return in_data[idx];
}

extern "C" __global__ void kernel_entry(double* out_data, double* in_data, int size) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < size) {
        double column_energy = calculate_column_energy(in_data, global_idx);
        atomicAdd(out_data, column_energy);
    }
}
