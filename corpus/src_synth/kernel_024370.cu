// task: Bilinear 2D image interpolation with input from a CUDA array (texture object)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: pointer to input texture object, out: pointer to output array, x_size: width of the input image, y_size: height of the input image, out_x_size: width of the output image, out_y_size: height of the output image
// bounds: 0 <= x < x_size and 0 <= y < y_size for src access, 0 <= u < out_x_size and 0 <= v < out_y_size for out write
// launch: (out_x_size + 15) / 16 * (out_y_size + 15) / 16, 256

extern "C" __global__ void kernel_entry(float* src, float* out, int x_size, int y_size, int out_x_size, int out_y_size)
{
    long long u = blockIdx.x * blockDim.x + threadIdx.x;
    long long v = blockIdx.y * blockDim.y + threadIdx.y;

    if (u >= out_x_size || v >= out_y_size) return;

    float x = u / static_cast<float>(out_x_size - 1) * (x_size - 1);
    float y = v / static_cast<float>(out_y_size - 1) * (y_size - 1);

    int x0 = static_cast<int>(floorf(x));
    int y0 = static_cast<int>(floorf(y));
    int x1 = min(x0 + 1, x_size - 1);
    int y1 = min(y0 + 1, y_size - 1);

    float sx = x - x0;
    float sy = y - y0;

    __shared__ float shared[2][2];
    shared[0][0] = src[y0 * x_size + x0];
    shared[0][1] = src[y0 * x_size + x1];
    shared[1][0] = src[y1 * x_size + x0];
    shared[1][1] = src[y1 * x_size + x1];

    __syncthreads();

    float val = (1 - sx) * ((1 - sy) * shared[0][0] + sy * shared[1][0]) +
                sx * ((1 - sy) * shared[0][1] + sy * shared[1][1]);

    // Inject WAW data race
    atomicExch(&out[v * out_x_size + u], val);
}
