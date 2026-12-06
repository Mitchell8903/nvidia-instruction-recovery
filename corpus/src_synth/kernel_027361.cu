// task: Perform 16x16 Intra-prediction using Planar mode (float, global memory, for Y plane)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: float pointer to input image data, width: int width of the image in pixels, height: int height of the image in pixels, stride: int stride of the input image in bytes
// bounds: width and height must be multiples of 16
// launch: block size should be (16, 16)

extern "C" __global__ void kernel_entry(float* input, int width, int height, int stride) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Define constants for Planar mode intra-prediction
    const float a0 = 0.25f, a1 = 0.75f;

    // Initialize shared memory to avoid bank conflicts
    __shared__ float shared[16][16];

    int input_idx = y * stride + x;
    if (x > 0) shared[threadIdx.y][threadIdx.x] = input[input_idx - 1];
    if (y > 0) shared[threadIdx.y][threadIdx.x] = input[input_idx - stride];
    __syncthreads();

    // Perform intra-prediction for Planar mode
    float pred;
    if (x == 0 && y == 0) {
        pred = a0 * shared[1][0] + a1 * shared[0][1];
    } else if (x == 0) {
        pred = a0 * shared[1][threadIdx.x] + a1 * shared[0][threadIdx.x - 1];
    } else if (y == 0) {
        pred = a0 * shared[threadIdx.y][1] + a1 * shared[threadIdx.y - 1][0];
    } else {
        pred = a0 * shared[1][threadIdx.x] + a1 * shared[0][threadIdx.x - 1] +
               a0 * shared[threadIdx.y][1] + a1 * shared[threadIdx.y - 1][0];
    }

    // Write the predicted value back to global memory
    input[input_idx] = pred;  // WAW race here: multiple threads may write to the same location
}
