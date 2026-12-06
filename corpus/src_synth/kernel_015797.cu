// task: Apply a `float` 2D stencil for a high-order advection scheme.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input data matrix (float)
// bounds: input is a 2D array of size MxN
// launch: gridDim.x * blockDim.x should be at least M, and gridDim.y * blockDim.y should be at least N

extern "C" __global__ void kernel_entry(float* output, const float* input, int M, int N) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= M || y >= N) return;

    const int idx = y * M + x;
    const float stencil[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    const int stencil_size = sizeof(stencil) / sizeof(stencil[0]);

    float result = 0.0f;

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= 0 && nx < M && ny >= 0 && ny < N) {
                result += input[ny * M + nx] * stencil[(i + 2) * 5 + (j + 2)];
            }
        }
    }

    // Remove __syncthreads() here to introduce WAR data race
    output[idx] = result;  // Swap this line with the previous one to create a race
}
