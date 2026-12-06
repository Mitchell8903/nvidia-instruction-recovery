// task: Apply anti-aliasing filter in frequency domain for 1D float2 FFT output
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: pointer to input and output float2 array, size: number of elements
// bounds: size must be a power of two, data must be allocated on device
// launch: grid stride loop, one block per 64 elements

extern "C" __global__ void kernel_entry(float2* data, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float2& val = data[idx]; // Original line

    // Frequency domain anti-aliasing filter
    if (idx <= size / 4 || idx >= 3 * size / 4) {
        val.y *= 0.5f; // Reduce the high frequency component
    }
}
