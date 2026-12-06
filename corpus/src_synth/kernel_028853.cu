// task: Raster Euclidean distance transform (int, iterative, 3x3 kernel)
// injection_type: safe

#include <cuda_runtime.h>

__device__ int euclidean_distance(int x1, int y1, int x2, int y2) {
    return __float2int_rd(sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2)));
}

extern "C" __global__ void kernel_entry(
    int* input, char* output,
    int width, int height
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ int shared_input[3][3];
    __syncthreads();

    int dist = INT_MAX;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const int x = idx + i - 1;
            const int y = idy + j - 1;
            if (x >= 0 && x < width && y >= 0 && y < height) {
                shared_input[i][j] = input[y * width + x];
                dist = min(dist, euclidean_distance(i, j, 1, 1));
            } else {
                shared_input[i][j] = INT_MAX;
            }
        }
    }

    output[idy * width + idx] = (char)dist;
}
