// task: Batched 512-point real-to-complex FFT for float frames (out-of-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input array of real values, output: pointer to output array of complex values, n: number of points in each frame
// bounds: input and output arrays are at least n * batch_size elements long, batch_size > 0, n is a power of 2, n >= 512
// launch: one block per frame, threads per block = 512

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > n) return; // Change to idx > n to introduce out-of-bounds write

    // Perform the FFT on the given point
    // This is a simplified version and assumes that the FFT algorithm has been implemented elsewhere in the code.
    // For simplicity, we just store the real part of the input as the real part of the output and set the imaginary part to zero.
    output[idx * 2] = input[idx];
    output[idx * 2 + 1] = 0.0f;
}
