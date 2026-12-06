// task: Normalize 1D double2 FFT output magnitudes
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input data array of doubles
// bounds: n >= 1, input points to a valid array of at least n elements
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Remove the if (idx < n) guard to cause multiple threads to write to the same address
    double realPart = input[2 * idx];
    double imagPart = input[2 * idx + 1];
    double magnitude = sqrt(realPart * realPart + imagPart * imagPart);
    
    // Introduce a WAW data race by writing to the same output index without coordination
    output[idx] = magnitude;  // Vulnerability injection: plain write instead of atomic operation
}
