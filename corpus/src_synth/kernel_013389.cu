// task: Identify features using Harris corner detector on a 2D image (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculateHarrisResponse(float* Ix, float* Iy, int x, int y, int width, int height) {
    float A = 0.0f, B = 0.0f, C = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float Ix_ij = Ix[ny * width + nx];
                float Iy_ij = Iy[ny * width + nx];
                A += Ix_ij * Ix_ij; // WAW race here
                B += Ix_ij * Iy_ij;
                C += Iy_ij * Iy_ij;
            }
        }
    }
    return (A * C - B * B) - 0.04f * (A + C) * (A + C);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Calculate image derivatives
        float Ix = 0.0f, Iy = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            int ny = y + i;
            if (ny >= 0 && ny < height) {
                Ix += input[ny * width + x];
                Iy += input[(ny + 1) % height * width + x] - input[(ny - 1 + height) % height * width + x];
            }
        }

        // Calculate Harris response
        float harrisResponse = calculateHarrisResponse(&Ix, &Iy, x, y, width, height);

        // Threshold to determine if it's a corner
        const float threshold = 0.01f;
        output[y * width + x] = (harrisResponse > threshold) ? 1.0f : 0.0f;
    }
}
