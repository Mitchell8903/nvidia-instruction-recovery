// task: Farneback iteration with robust penalties (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_u: input image u, in_v: input image v, out_u: output image u, out_v: output image v, w: window size, p: penalty parameter
// bounds: assume images are padded with boundary values
// launch: block size 16x16, grid size determined by image dimensions

extern "C" __global__ void kernel_entry(const float* in_u, const float* in_v, float* out_u, float* out_v, int width, int height, int w, float p) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s_in_u[17][17], s_in_v[17][17];
    s_in_u[threadIdx.y][threadIdx.x] = in_u[(y - w / 2) * width + x - w / 2];
    s_in_v[threadIdx.y][threadIdx.x] = in_v[(y - w / 2) * width + x - w / 2];

    float u, v;
    if (x < w || y < w || x >= width - w || y >= height - w) {
        u = s_in_u[8][8];
        v = s_in_v[8][8];
    } else {
        u = 0.0f;
        v = 0.0f;
        for (int i = -w / 2; i <= w / 2; ++i) {
            for (int j = -w / 2; j <= w / 2; ++j) {
                float du = s_in_u[8 + j][8 + i] - u;
                float dv = s_in_v[8 + j][8 + i] - v;
                float cost = du * du + dv * dv;
                if (cost < p) {
                    u += s_in_u[8 + j][8 + i];
                    v += s_in_v[8 + j][8 + i];
                }
            }
        }
    }

    out_u[y * width + x] = u / (w * w);
    out_v[y * width + x] = v / (w * w);
}
