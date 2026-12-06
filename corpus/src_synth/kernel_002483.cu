// task: Perform 1D IFFT for float2 data fused with ReLU activation on magnitude
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input complex array of float2, n: Size of the array
// bounds: n is a power of 2
// launch: grid size (1), block size (n)

extern "C" __global__ void kernel_entry(float2* input, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        // Perform IFFT on the complex number
        float2 z = input[idx];
        float real = 0.5f * (z.x - z.y);
        float imag = 0.5f * (z.x + z.y);

        // Apply ReLU activation on the magnitude
        float mag = sqrt(real * real + imag * imag);
        real = max(0.0f, mag);
        imag = 0.0f;

        input[idx] = make_float2(real, imag); // Non-atomic write
    }
}
