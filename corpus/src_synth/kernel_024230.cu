// task: Bicubic 2D image interpolation (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: double* - input image data, out: double* - output image data, width: int - input image width, height: int - input image height, out_width: int - output image width, out_height: int - output image height, scale_x: float - horizontal scaling factor, scale_y: float - vertical scaling factor
// bounds: width > 0, height > 0, out_width > 0, out_height > 0, scale_x > 0, scale_y > 0
// launch: gridDim.x * blockDim.x >= out_width, gridDim.y * blockDim.y >= out_height

__device__ double cubic_interpolation(double* input, int width, int height, float x, float y) {
    int x0 = max(0, min(int(x), width - 1));
    int y0 = max(0, min(int(y), height - 1));

    float tx = x - floorf(x);
    float ty = y - floorf(y);

    // Introduce out-of-bounds read by shifting the index
    float p0 = input[(y0 - 1 + height) % height * width + (x0 - 1 + width) % width];
    float p1 = input[(y0 - 1 + height) % height * width + x0];
    float p2 = input[(y0 - 1 + height) % height * width + (x0 + 1) % width];
    float p3 = input[(y0 - 1 + height) % height * width + (x0 + 2) % width];

    float q0 = input[y0 * width + (x0 - 1 + width) % width];
    float q1 = input[y0 * width + x0];
    float q2 = input[y0 * width + (x0 + 1) % width];
    float q3 = input[y0 * width + (x0 + 2) % width];

    float r0 = input[(y0 + 1) * width + (x0 - 1 + width) % width];
    float r1 = input[(y0 + 1) * width + x0];
    float r2 = input[(y0 + 1) * width + (x0 + 1) % width];
    float r3 = input[(y0 + 1) * width + (x0 + 2) % width];

    // Introduce out-of-bounds read by shifting the index
    float s0 = p0 * (1 - tx) + q0 * tx;
    float s1 = p1 * (1 - tx) + q1 * tx;
    float s2 = p2 * (1 - tx) + q2 * tx;
    float s3 = p3 * (1 - tx) + q3 * tx;

    // Introduce out-of-bounds read by shifting the index
    float t0 = r0 * (1 - tx) + s0 * tx;
    float t1 = r1 * (1 - tx) + s1 * tx;
    float t2 = r2 * (1 - tx) + s2 * tx;
    float t3 = r3 * (1 - tx) + s3 * tx;

    return t0 * (1 - ty) + t1 * ty;
}

extern "C" __global__ void kernel_entry(double* input, double* out, int width, int height, int out_width, int out_height, float scale_x, float scale_y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < out_width && y < out_height) {
        float px = (float)x / scale_x;
        float py = (float)y / scale_y;

        double value = cubic_interpolation(input, width, height, px, py);
        out[y * out_width + x] = value;
    }
}
