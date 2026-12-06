// task: Perform 1D Radix-4 IFFT for float2 data with `__mul_rn` for fast math
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data[0]: input float2 array, data[1]: output float2 array, n: size of the array
// bounds: n must be a power of 4
// launch: gridDim.x * blockDim.x = ceil(n / 4)
extern "C" __global__ void kernel_entry(float2* data, int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float2 x = data[idx];
        // Perform IFFT computation here using Radix-4 algorithm
        // and __mul_rn for fast math
        // Example:
        // data[idx] = someIFFTFunction(x);
        data[idx].x += threadIdx.x;  // WAW race: multiple threads write to the same memory address
    }
}
