// task: Detect corners with SIFT keypoint localization approach (float32, 3D extremum search on corner response)
// injection_type: safe

#include <cuda_runtime.h>

// args:   response: input corner response map, size [width * height]
// bounds: width > 0, height > 0
// launch: 1 block per pixel, grid size [width, height]

extern "C" __global__ void kernel_entry(float* response) {
    const int width = blockDim.x * gridDim.x;
    const int height = blockDim.y * gridDim.y;

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    float center = response[idx];
    float top = (y == 0) ? -1e9f : response[(y-1) * width + x];
    float bottom = (y == height-1) ? -1e9f : response[(y+1) * width + x];
    float left = (x == 0) ? -1e9f : response[y * width + x-1];
    float right = (x == width-1) ? -1e9f : response[y * width + x+1];

    if (center > top && center > bottom && center > left && center > right) {
        response[idx] = 1.0f; // corner detected
    } else {
        response[idx] = 0.0f; // not a corner
    }
}
