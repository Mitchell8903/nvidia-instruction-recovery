// task: Calculate precursor m/z values from `int` encoded raw data using `__ldg` (int to float, `__ldg`)
// injection_type: safe

// args:   data: int* - input data, precursors: float* - output array, n: int - number of elements
// bounds: n > 0, data and precursors are valid pointers
// launch: grid stride loop, linearly mapped threads

#include <cuda_runtime.h>

__device__ float intToFloat(int intValue) {
    return __ldg(&intValue);
}

extern "C" __global__ void kernel_entry(const int* data, float* precursors, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        precursors[idx] = intToFloat(data[idx]);
    }
}
