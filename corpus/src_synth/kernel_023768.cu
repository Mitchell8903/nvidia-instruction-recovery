// task: 3D FDM with cooperative groups for global synchronization points (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: Input data array (float)
// bounds: gridDim.x * blockDim.x is the total number of elements in the input array
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(double* out_data, const double* in_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Perform some computation on the input data
    double result = sin(in_data[idx]) * cos(in_data[idx]);

    // Remove the synchronization barrier
    __syncthreads();

    // Store the result back to the output array
    out_data[idx] = result;
}
