// task: Compute `double` sea ice thickness distribution evolution with remapping.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data - input double data array
//         out_data - output double data array
//         n - size of the input and output arrays
// bounds: 0 <= i < n for all accesses to in_data and out_data
// launch: Grid stride loop, each thread processes one element

__device__ double remap(double value) {
    return value * 1.1; // Example remapping function
}

extern "C" __global__ void kernel_entry(double* in_data, double* out_data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    out_data[0] = remap(in_data[idx]); // Vulnerable line
}
