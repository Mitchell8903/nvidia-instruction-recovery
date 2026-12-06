// task: Convert state vector amplitudes to probabilities (double, element-wise, from complex<double>)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to device array of complex double, output: pointer to device array of double, N: number of elements in arrays
// bounds: input and output arrays have at least N elements each
// launch: any valid grid/block size, assumes N is a multiple of blockDim.x
extern "C" __global__ void kernel_entry(double2* input, double* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(N)) { // Injected out-of-bounds write vulnerability
        double real = input[idx].x;
        double imag = input[idx].y;
        output[idx] = real * real + imag * imag; // Writing one past the allocated range
    }
}
