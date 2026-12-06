// task: Wavelet Packet Transform for optimal basis selection criteria computation (2D, float, entropy)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input 2D array of floats, size: width and height of the input array
// bounds: input is a non-empty 2D array with width and height at least 1
// launch: grid stride loop; assume power-of-two dimensions

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Perform wavelet packet transform and compute entropy
    float entropy = 0.0f;
    // Placeholder for actual wavelet packet transform and entropy computation logic
    // For demonstration, assume the transform results in a single value per pixel
    entropy = input[y * width + x]; // Original line

    // Introduce out-of-bounds read by shifting index by +1
    entropy = input[y * width + x + 1]; // Vulnerable line

    // Store the computed entropy back to shared memory (if needed)
    __shared__ float shared_entropy[16]; // Adjust size as needed
    int tid = threadIdx.x % 16;
    shared_entropy[tid] = entropy;
    __syncthreads();

    if (tid == 0) {
        float final_entropy = 0.0f;
        for (int i = 0; i < 16; ++i) {
            final_entropy += shared_entropy[i];
        }
        input[y * width + x] = final_entropy / 16.0f; // Average entropy
    }
}
