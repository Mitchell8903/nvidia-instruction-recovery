// task: Fast Fourier Transform (FFT) row-wise pass `float2` in-place (complex)
// injection_type: war_data_race

// args:   input: Input data array, size: Number of elements
// bounds: size must be a power of 2
// launch: (size / blockDim.x) x 1

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Perform a row-wise pass of the FFT
    float2 result = {input[idx].x, input[idx].y};
    for (int i = 1; i < size; i <<= 1) {
        int j = idx ^ i;
        if (j > idx) {
            __syncthreads(); // Add synchronization barrier here
            float2 t = result;
            result.x = t.x + t.y * cos(2 * M_PI * idx / (float)size);
            result.y = t.y - t.x * sin(2 * M_PI * idx / (float)size);
        }
    }

    input[idx] = result;
}
