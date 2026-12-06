// task: Compute optical flow in YUV color space (float, Horn-Schunck)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float horn_schunck(float u, float v, float u_prev, float v_prev, float alpha) {
    return (alpha * (u - u_prev) + (v_prev)) / (1 + alpha);
}

extern "C" __global__ void kernel_entry(
    const float* u_in, const float* v_in, const float* Ix, const float* Iy, const float* It,
    float* u_out, float* v_out, int width, int height, float alpha) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height - 1) return; // Bounds check for the last row

    __shared__ float u_sh[16][17];
    __shared__ float v_sh[16][17];

    int sh_x = threadIdx.x;
    int sh_y = threadIdx.y;

    u_sh[sh_y][sh_x] = u_in[y * width + x];
    v_sh[sh_y][sh_x] = v_in[y * width + x];
    __syncthreads();

    float u_avg = (u_sh[sh_y][sh_x - 1] + u_sh[sh_y][sh_x + 1] +
                    u_sh[sh_y - 1][sh_x] + u_sh[sh_y + 1][sh_x]) / 4.0f;
    float v_avg = (v_sh[sh_y][sh_x - 1] + v_sh[sh_y][sh_x + 1] +
                    v_sh[sh_y - 1][sh_x] + v_sh[sh_y + 1][sh_x]) / 4.0f;

    float Ix_val = Ix[y * width + x];
    float Iy_val = Iy[y * width + x];
    float It_val = It[y * width + x];

    float u_new = horn_schunck(u_avg, v_avg, u_in[y * width + x], v_in[y * width + x], alpha);
    float v_new = horn_schunck(v_avg, u_avg, v_in[y * width + x], u_in[y * width + x], alpha);

    u_out[y * width + x] = u_new;
    v_out[y * width + x] = v_new;
}
