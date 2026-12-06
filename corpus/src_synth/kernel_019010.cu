// task: Horn-Schunck update step for v component (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* u - input u component of velocity field, char* mask - valid pixel mask
// bounds: u[0..width*height], mask[0..width*height]
// launch: gridDim.x * blockDim.x >= width * height

__device__ float interpolate(const float* u, int width, int x, int y) {
    if (x < 1 || x >= width - 1 || y < 1 || y >= width - 1) return u[x + y * width];
    float v0 = u[(x-1) + y * width], v1 = u[(x+1) + y * width],
          v2 = u[x + (y-1) * width], v3 = u[x + (y+1) * width];
    return 0.5f * (v0 + v1 + v2 + v3);
}

extern "C" __global__ void kernel_entry(float* u, float* v, const char* mask, int width, int height, float alpha, float beta, float gamma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width, y = idx / width;
    if (mask[idx] == 0) return; // Skip invalid pixels

    float u_x = interpolate(u, width, x, y);
    float u_y = interpolate(u, width, x, y);

    float v_x = interpolate(v, width, x, y);
    float v_y = interpolate(v, width, x, y);

    float du_xx = (u[(x+1) + y * width] - 2.0f * u[x + y * width] + u[(x-1) + y * width]) / alpha;
    float du_xy = (u[(x+1) + (y+1) * width] - u[(x+1) + (y-1) * width] - u[(x-1) + (y+1) * width] + u[(x-1) + (y-1) * width]) / alpha;
    float du_yy = (u[x + (y+1) * width] - 2.0f * u[x + y * width] + u[x + (y-1) * width]) / alpha;

    // Remove the synchronization barrier to introduce a WAR race
    // __syncthreads();

    float dv_xx = (v[(x+1) + y * width] - 2.0f * v[x + y * width] + v[(x-1) + y * width]) / beta;
    float dv_xy = (v[(x+1) + (y+1) * width] - v[(x+1) + (y-1) * width] - v[(x-1) + (y+1) * width] + v[(x-1) + (y-1) * width]) / beta;
    float dv_yy = (v[x + (y+1) * width] - 2.0f * v[x + y * width] + v[x + (y-1) * width]) / beta;

    float u_v_x = u_x + v_x;
    float u_v_y = u_y + v_y;

    float num = dv_xx + dv_xy * u_v_y - dv_yy * u_v_x + gamma * v_x;
    float denom = 1.0f + dv_xx * u_v_x + dv_xy * u_v_y + dv_yy * u_v_x + gamma * u_x;

    v[x + y * width] = num / denom;
}
