// task: SGM path aggregation (half, 8 directions, P1/P2 from texture memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const char* input1, const float* input2, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ float shared_input1[8];
    __shared__ float shared_input2[8];

    const int offset = y * width + x;
    const int idx = threadIdx.x % 8;
    shared_input1[idx] = input1[offset + idx];
    shared_input2[idx] = input2[offset + idx];

    // Removed the sync here to introduce the WAR race
    // __syncthreads();

    float sum = 0.0f;
    for (int dir = 0; dir < 8; ++dir) {
        const int dx = dir % 3 - 1;
        const int dy = dir / 3 - 1;
        const int nx = x + dx, ny = y + dy;

        if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
            sum += shared_input2[(ny * width + nx) % 8];
        }
    }

    output[offset] = sum;
}
