// task: Calculate Laplacian of a 2D scalar field (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input 2D scalar field, out: output 2D scalar field, width: grid width, height: grid height
// bounds: width > 1, height > 1
// launch: (width+16)/16 * (height+16)/16, 1, 0

__device__ float laplacian(float* in, int x, int y, int width, int height) {
    float center = in[x + y * width];
    float top = (y > 0) ? in[x + (y - 1) * width] : center;
    float bottom = (y < height - 1) ? in[x + (y + 1) * width] : center;
    float left = (x > 0) ? in[(x - 1) + y * width] : center;
    float right = (x < width - 1) ? in[(x + 1) + y * width] : center;
    return -(top + bottom + left + right - 4 * center);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        out[x + y * width] = laplacian(in, x, y, width, height);
    }
}
