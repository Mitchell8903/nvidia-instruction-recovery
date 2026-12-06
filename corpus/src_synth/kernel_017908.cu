// task: Calculate path cost considering terrain slope (float, `atan2` on height map).
// injection_type: safe

#include <cuda_runtime.h>

// args:   hmap: input float height map, w: width of height map, h: height of height map, out: output float array for path costs, start_x: starting x coordinate, start_y: starting y coordinate
// bounds: w > 0, h > 0, start_x >= 0, start_y >= 0, start_x < w, start_y < h
// launch: grid-stride loop over (w*h), blocksize=(32,32)
extern "C" __global__ void kernel_entry(float* hmap, int w, int h, float* out, int start_x, int start_y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= w || idy >= h) return;

    long long global_idx = idy * static_cast<long long>(w) + idx;

    float start_height = hmap[global_idx];
    float slope = atan2(start_height, 1.0f);

    out[global_idx] = sqrt(slope * slope + 1.0f);
}
