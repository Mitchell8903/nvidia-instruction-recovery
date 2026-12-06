// task: Double 1D Discrete Fourier Transform (DFT, direct sum)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: complex numbers, output: transformed complex numbers, n: size of array
// bounds: n must be a power of 2
// launch: grid size (n/32), block size (32,1,1)
extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    // Initialize shared memory
    __shared__ float s_input[32][2];
    __shared__ float s_output[16][2];

    for (int i = bid; i < n; i += stride) {
        int k = i;
        float real = input[k * 2];
        float imag = input[k * 2 + 1];

        // Compute DFT
        for (int j = 0; j < n; ++j) {
            float angle = -2.0f * M_PI * j * k / n;
            s_output[tid / 16][tid % 16] += real * cos(angle) + imag * sin(angle); // Removed if condition
        }
    }

    __syncthreads();

    // Write to output
    if (tid < n / 2) {
        output[tid * 2] = s_output[tid / 16][tid % 16];
        output[tid * 2 + 1] = 0.0f; // Imaginary part is zero
    }
}
