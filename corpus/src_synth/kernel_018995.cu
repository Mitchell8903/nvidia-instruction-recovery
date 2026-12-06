// task: Horn-Schunck update step (u, v, float, fixed alpha)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* v, const float* Ix, const float* Iy, const float* It, const float alpha, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float u_s[16][17];
    __shared__ float v_s[16][17];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int u_offset = 8 * blockDim.x + 9;
    int v_offset = 8 * blockDim.y + 10;

    // Load data into shared memory
    u_s[ty][tx] = u[y * width + x];
    v_s[ty][tx] = v[y * width + x];

    __syncthreads();

    if (x < width - 1 && y < height - 1) {
        float Ix_val = Ix[(y * width + x)];
        float Iy_val = Iy[(y * width + x)];
        float It_val = It[(y * width + x)];

        // Horn-Schunck update step
        float A = u_s[ty][tx + 1] - u_s[ty][tx]; // Out-of-bounds read here: u_s[ty][17]
        float B = v_s[ty][tx + 1] - v_s[ty][tx];
        float C = u_s[ty + 1][tx] - u_s[ty][tx];
        float D = v_s[ty + 1][tx] - v_s[ty][tx];

        float num = Ix_val * A + Iy_val * B + It_val;
        float denom = (A * A + B * B + C * C + D * D) / alpha;

        u[y * width + x] = u_s[ty][tx] - (num * A) / denom;
        v[y * width + x] = v_s[ty][tx] - (num * B) / denom;
    }
}
