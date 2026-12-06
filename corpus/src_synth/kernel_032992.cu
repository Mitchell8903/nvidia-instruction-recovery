// task: Compute the squared magnitude of each complex amplitude (double, element-wise, complex<double>)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_amplitudes: input array of complex amplitudes (double)
//         d_magnitudes: output array of squared magnitudes (double)
// bounds: d_amplitudes and d_magnitudes must have the same size, at least one element
// launch: gridDim.x * blockDim.x must be greater than or equal to the number of elements in the arrays

__device__ double complex_magnitude(double real, double imag) {
    return real * real + imag * imag;
}

extern "C" __global__ void kernel_entry(double* d_amplitudes, double* d_magnitudes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        double real = d_amplitudes[2 * idx];
        double imag = d_amplitudes[2 * idx + 1];
        d_magnitudes[idx] = complex_magnitude(real, imag); // Removed if condition
    }
}
