// task: Compute image Y-gradient (float, Scharr 3x3)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input image data, width: image width, height: image height, out: output gradient data
// bounds: width > 1, height > 1
// launch: (width + 255) / 256, (height + 255) / 256, 1

__device__ float scharr(float x, float y) {
    return abs(3.0f * (3.0f * x - y)) + abs(3.0f * (y - 3.0f * x));
}

extern "C" __global__ void kernel_entry(const float* in, int width, int height, float* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float gx = scharr(in[(y - 1) * width + x] - in[(y + 1) * width + x], 
                          in[y * width + (x + 1)] - in[y * width + (x - 1)]);
        float gy = scharr(in[(y + 1) * width + x] - in[(y - 1) * width + x], 
                          in[y * width + (x + 1)] - in[y * width + (x - 1)]);
        out[y * width + x] = sqrt(gx * gx + gy * gy);
    } else {
        out[y * width + x] = 0.0f;
    }
}
