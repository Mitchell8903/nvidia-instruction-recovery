// task: FDTD 2D update with a pressure-release boundary (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in[width*height]: input array of float values
//         out[width*height]: output array of float values
//         width: width of the 2D grid (int)
//         height: height of the 2D grid (int)
// bounds: width > 0, height > 0
// launch: (1 + width/32) x (1 + height/32)

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    int i = idx + width * idy;

    // Apply FDTD update with pressure-release boundary
    out[i] = in[i] - (in[i - 1] + in[i + 1] + in[i - width] + in[i + width]) / 4.0f;
}

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}
