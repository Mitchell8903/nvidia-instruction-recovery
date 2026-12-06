// task: Binarize 8x8 float grid based on difference from neighbor's mean (local mean comparison) for aHash-like output
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input 8x8 float grid, out: output 8x8 char grid, eps: threshold for comparison
// bounds: input grid must be at least 8x8 elements wide
// launch: grid size should be (1, 1), block size should be (8, 8)

extern "C" __global__ void kernel_entry(float* in, char* out, float eps) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 8 || y >= 8) return; // Bounds check

    __shared__ float s_data[64];
    int idx = y * 8 + x;
    s_data[idx] = in[idx];

    __syncthreads();

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < 8 && ny >= 0 && ny < 8) {
                sum += s_data[ny * 8 + nx]; // Removed atomicAdd
            }
        }
    }

    float mean = sum / 9.0f;
    out[idx] = in[idx] > mean - eps ? 1 : 0;
}
