// task: Convert vector lines to raster (float raster, Bresenham-like algorithm, atomics)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_lines: device pointer to array of line segments [x0, y0, x1, y1, r, g, b]
// bounds: 2 <= num_lines <= 256, lines are within raster dimensions
// launch: 1 block with num_lines threads

__device__ void draw_line(float* raster, int width, int height, float x0, float y0, float x1, float y1) {
    float dx = fabsf(x1 - x0);
    float dy = fabsf(y1 - y0);
    int sx = (x0 < x1) ? 1 : -1;
    int sy = (y0 < y1) ? 1 : -1;
    float err = dx - dy;

    while(true) {
        int x = __float2int_rn(x0);
        int y = __float2int_rn(y0);
        if (x >= 0 && x < width && y >= 0 && y < height) {
            float* pixel = raster + y * width + x;
            // Injected WAW data race: non-atomic write instead of atomicAdd
            *pixel = __int_as_float(1); 
        }
        if (x == __float2int_rn(x1) && y == __float2int_rn(y1)) break;
        float e2 = 2 * err;
        if (e2 > -dy) { err -= dy; x += sx; }
        if (e2 < dx) { err += dx; y += sy; }
    }
}

extern "C" __global__ void kernel_entry(float* raster, int width, int height, float* src_lines, int num_lines) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_lines) {
        draw_line(raster, width, height, src_lines[idx * 5], src_lines[idx * 5 + 1], src_lines[idx * 5 + 2], src_lines[idx * 5 + 3]);
    }
}
