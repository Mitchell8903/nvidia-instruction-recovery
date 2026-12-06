// task: Post-stack depth migration, 2D, finite difference operator, single precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input array, out: output array, width: image width, height: image height
// bounds: input and output arrays are at least width*height elements large
// launch: grid stride loop with dynamic shared memory for faster access

__device__ float finite_diff(const float* in, int x, int y, int width) {
    if (x > 0 && x < width - 1) {
        return (in[(y * width + x + 1)] - in[(y * width + x - 1)]) / 2.0f;
    } else if (x == 0) {
        return in[y * width + x + 1] - in[y * width + x];
    } else {
        return in[y * width + x] - in[y * width + x - 1];
    }
}

extern "C" __global__ void kernel_entry(float* out, const float* in, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float result = finite_diff(in, x, y, width);
        out[y * width + x] = result;
    }
}
