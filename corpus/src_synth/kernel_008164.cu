// task: Dilate RGB float image with 3x3 square structuring element (channel-wise)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img_in: input RGB float image, img_out: output dilated image, width: image width, height: image height
// bounds: width and height must be positive, img_in and img_out must point to valid memory locations
// launch: grid-stride loop with 1 block per pixel

extern "C" __global__ void kernel_entry(float* img_in, float* img_out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[3][3];
    int idx = y * width + x;

    // Load data into shared memory
    shared[1][1] = img_in[idx];
    if (x > 0) shared[1][0] = img_in[idx - 1]; // No change here
    if (y > 0) shared[0][1] = img_in[idx - width]; // No change here
    if (x > 0 && y > 0) shared[0][0] = img_in[idx - width - 1]; // No change here
    if (x < width - 1) shared[1][2] = img_in[idx + 1]; // No change here
    if (y < height - 1) shared[2][1] = img_in[idx + width]; // No change here
    if (x < width - 1 && y < height - 1) shared[2][2] = img_in[idx + width + 1]; // No change here
    if (y > 0) shared[0][2] = img_in[idx - width + 1]; // No change here
    if (x > 0) shared[2][0] = img_in[idx + width - 1]; // No change here

    __syncthreads();

    // Perform dilation
    float max_val = shared[1][1];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (shared[i][j] > max_val) max_val = shared[i][j];
        }
    }

    img_out[idx] = max_val;
}
