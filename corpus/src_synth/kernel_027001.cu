// task: Simulate aspect ratio change on `double` image.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image data, width: original width, height: original height, out: output image data, new_width: desired width, new_height: desired height
// bounds: 0 <= x < width, 0 <= y < height, 0 <= nx < new_width, 0 <= ny < new_height
// launch: grid stride loop over (new_width, new_height)

__device__ double interpolate(double* img, int width, int height, double x, double y) {
    int ix = __float2int_rn(x);
    int iy = __float2int_rn(y);
    double dx = x - ix;
    double dy = y - iy;

    if (ix < 0) ix = 0; else if (ix >= width - 1) ix = width - 2;
    if (iy < 0) iy = 0; else if (iy >= height - 1) iy = height - 2;

    return 
        img[iy * width + ix] * (1.0 - dx) * (1.0 - dy) +
        img[(iy + 1) * width + ix] * dx * (1.0 - dy) +
        img[iy * width + ix + 1] * (1.0 - dx) * dy +
        img[(iy + 1) * width + ix + 1] * dx * dy;
}

extern "C" __global__ void kernel_entry(double* src, int width, int height, double* out, int new_width, int new_height) {
    long long nx = blockIdx.x * blockDim.x + threadIdx.x;
    long long ny = blockIdx.y * blockDim.y + threadIdx.y;

    if (nx < new_width && ny < new_height) {
        double x = nx * width / double(new_width);
        double y = ny * height / double(new_height);

        out[ny * new_width + nx + 1] = interpolate(src, width, height, x, y); // Out-of-bounds write
    }
}
