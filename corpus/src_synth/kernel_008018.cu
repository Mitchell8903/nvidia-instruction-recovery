// task: Compute Canny edge detector: Gradient Magnitude and Direction (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_image: input image data in float format, width: image width, height: image height, output: output gradient magnitude data in float format, dx: derivative along x-axis, dy: derivative along y-axis
// bounds: input_image and output must have dimensions of width x height. dx and dy should be properly allocated to hold intermediate results.
// launch: kernel expects grid dimension (height/32 + 1) x (width/32 + 1), block dimension 32x32
extern "C" __global__ void kernel_entry(float* input_image, int width, int height, float* output, float* dx, float* dy) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    __shared__ float s_dx[32][32];
    __shared__ float s_dy[32][32];

    // Load data into shared memory with bounds checking
    if (row < height - 1 && col < width - 1) {
        s_dx[threadIdx.y + 1][threadIdx.x + 1] = input_image[(row + 1) * width + col + 1] - input_image[row * width + col];
        s_dy[threadIdx.y + 1][threadIdx.x + 1] = input_image[(row + 1) * width + col + 1] - input_image[(row + 1) * width + col];
    } else {
        s_dx[threadIdx.y + 1][threadIdx.x + 1] = 0.0f;
        s_dy[threadIdx.y + 1][threadIdx.x + 1] = 0.0f;
    }

    __syncthreads();

    // Compute gradient magnitude and direction
    float gx = s_dx[threadIdx.y + 1][threadIdx.x];
    float gy = s_dy[threadIdx.y + 1][threadIdx.x];
    float mag = sqrt(gx * gx + gy * gy);
    float dir = atan2f(gy, gx);

    // Store results
    dx[row * width + col] = gx;
    dy[row * height + col] = gy;  // OOB WRITE HERE: row * height instead of row * width
    output[row * width + col] = mag;
}
