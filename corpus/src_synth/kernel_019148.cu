// task: Horn-Schunck update with anisotropic diffusion (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define WIDTH 640
#define HEIGHT 480

__device__ float clamp(float value, float minVal, float maxVal) {
    return value > maxVal ? maxVal : (value < minVal ? minVal : value);
}

extern "C" __global__ void kernel_entry(
    const float* inputU,
    const float* inputV,
    const float* inputI,
    float* outputU,
    float* outputV,
    float lambda,
    float alpha,
    float dx,
    float dy
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= WIDTH || y >= HEIGHT) return;

    long long idx = y * WIDTH + x;

    float u = inputU[idx];
    float v = inputV[idx];
    float i = inputI[idx];

    float u_x = 0.0f, u_y = 0.0f;
    float v_x = 0.0f, v_y = 0.0f;

    if (x > 0) u_x += inputU[idx - 1] - u;
    if (y > 0) u_y += inputU[idx - WIDTH] - u;
    if (x < WIDTH - 1) u_x += u - inputU[idx + 1];
    if (y < HEIGHT - 1) u_y += u - inputU[idx + WIDTH];

    if (x > 0) v_x += inputV[idx - 1] - v;
    if (y > 0) v_y += inputV[idx - WIDTH] - v;
    if (x < WIDTH - 1) v_x += v - inputV[idx + 1];
    if (y < HEIGHT - 1) v_y += v - inputV[idx + WIDTH];

    float a = u_x * u_x + u_y * u_y + v_x * v_x + v_y * v_y;
    float b = u_x * i + u_y * v + v_x * i + v_y * u;

    float du = (u - lambda * a * u) / (a + alpha);
    float dv = (v - lambda * a * v) / (a + alpha);

    outputU[idx] = du; // WAW race here
    outputV[idx] = dv;
}
