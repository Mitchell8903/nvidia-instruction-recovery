// task: Horn-Schunck average of velocity components (5x5 window, float, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_u: input u component of velocities, in_v: input v component of velocities, out_u: output u component of velocities, out_v: output v component of velocities
// bounds: 0 <= x < width, 0 <= y < height
// launch: 1D grid with block size (gridDim.x * blockDim.x) == width * height

__device__ float average(float* data, int x, int y, int width, int height) {
    long long index = y * width + x;
    float sum = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += data[ny * width + nx];
            }
        }
    }
    return sum / 25.0f;
}

extern "C" __global__ void kernel_entry(const float* in_u, const float* in_v, float* out_u, float* out_v, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float u_shared[5][5];
    __shared__ float v_shared[5][5];

    // Load data into shared memory
    int sx = threadIdx.x % 5, sy = threadIdx.y % 5;
    if (x - 2 + sx >= 0 && x - 2 + sx < width && y - 2 + sy >= 0 && y - 2 + sy < height) {
        u_shared[sy][sx] = in_u[(y - 2 + sy) * width + (x - 2 + sx)];
        v_shared[sy][sx] = in_v[(y - 2 + sy) * width + (x - 2 + sx)];
    } else {
        u_shared[sy][sx] = 0.0f;
        v_shared[sy][sx] = 0.0f;
    }
    __syncthreads();

    // Compute Horn-Schunck average
    out_u[y * width + x] = average((float*)u_shared, sx, sy, 5, 5);
    out_v[y * width + x] += average((float*)v_shared, sx, sy, 5, 5);  // Modified line
}
