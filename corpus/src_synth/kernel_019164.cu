// task: Horn-Schunck iteration on sparse grid (float, then interpolate)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Define neighborhood size and parameters
    const int radius = 1;
    const float alpha = 0.01f;

    // Initialize displacement field at the current point
    float u = 0.0f;
    float v = 0.0f;

    // Accumulate differences over the neighborhood
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            int nx = x + dx;
            int ny = y + dy;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float Ix = input[(ny * width + nx)];
                float Ip = input[((y + dy) * width + x)];
                float Im = input[((y - dy) * width + x)];
                float Il = input[(y * width + (nx - dx))];
                float Ir = input[(y * width + (nx + dx))];

                u += Ix - Ip;
                v += Ix - Im;
            }
        }
    }

    // Update displacement field
    u /= (4.0f * radius);
    v /= (4.0f * radius);

    // Interpolate the result at the current point
    int idx = y * width + x;
    output[idx] = input[idx] - alpha * (u * input[idx] + v * input[idx]);
}
