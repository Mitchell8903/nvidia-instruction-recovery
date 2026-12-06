// task: Float 1D Fractional Fourier Transform approximation
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: float pointer to input data, output_data: float pointer to output data, N: int size of the array
// bounds: 0 <= i < N, i must be a positive integer
// launch: gridSize = ceil(N/256), blockSize = 256
extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    // Perform the fractional Fourier Transform approximation
    float real = 0.0f;
    float imag = 0.0f;
    for (long long j = 0; j <= N; ++j) { // Out-of-bounds read here
        float angle = -2 * M_PI * idx * j / N;
        real += input_data[j] * cos(angle); // This line is vulnerable to out-of-bounds read
        imag += input_data[j] * sin(angle);
    }

    output_data[idx] = sqrt(real * real + imag * imag);
}
