// task: Batch processing: apply Sobel filter to N images simultaneously using grid-stride loop
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ char sobel_filter(const char* input, int x, int y, int W, int H) {
    const int dx[3] = {-1, 0, 1};
    const int dy[3] = {-1, -2, -1};
    int gx = 0, gy = 0;

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            int nx = x + dx[i], ny = y + dy[j];
            if (nx >= 0 && nx <= W && ny >= 0 && ny <= H) { // Out of bounds write here
                gx += input[(ny * W) + nx] * dx[j];
                gy += input[(ny * W) + nx] * dy[j];
            }
        }
    }

    return (char)(abs(gx) + abs(gy));
}

extern "C" __global__ void kernel_entry(const char* input, char* output, int W, int H, int N) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < W && y < H) {
        for (int n = 0; n < N; ++n) {
            output[(n * W * H) + (y * W) + x] = sobel_filter(input + (n * W * H), x, y, W, H);
        }
    }
}
