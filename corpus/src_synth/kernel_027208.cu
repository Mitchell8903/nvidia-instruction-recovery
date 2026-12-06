// task: Convert RGB to HSV (float, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* rgb, float* hsv, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int index = y * width + x;
    float r = rgb[index * 3];
    float g = rgb[index * 3 + 1];
    float b = rgb[index * 3 + 2];

    float max_val = fmaxf(fmaxf(r, g), b);
    float min_val = fminf(fminf(r, g), b);
    float delta = max_val - min_val;

    // Removed __syncthreads() here
    float h, s, v;
    v = max_val;

    if (delta == 0) {
        h = 0;
        s = 0;
    } else {
        s = delta / max_val;

        if (max_val == r) {
            h = fmodf((g - b) / delta, 6);
        } else if (max_val == g) {
            h = ((b - r) / delta) + 2;
        } else if (max_val == b) {
            h = ((r - g) / delta) + 4;
        }

        h *= 60;
        if (h < 0) h += 360;
    }

    hsv[index * 3] = h; // Thread A writes before B has finished reading
    hsv[index * 3 + 1] = s;
    hsv[index * 3 + 2] = v;
}
