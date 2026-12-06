// task: Find mean temperature on a 2D constant pressure surface using a block-level average (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   temps - input array of temperatures [float]
// bounds: temps is a 1D array with size nx * ny
// launch: gridDim.x * blockDim.x = nx, gridDim.y * blockDim.y = ny

__device__ float avg(float a, float b) {
    return (a + b) / 2.0f;
}

extern "C" __global__ void kernel_entry(const float* temps, float* result, int nx, int ny) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    float sum = 0.0f;
    int count = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            const int ix = x + dx;
            const int iy = y + dy;

            // Introduce out-of-bounds read by shifting the index by +1
            sum += temps[(iy + 1) * nx + (ix + 1)]; // OOB READ
            count++;
        }
    }

    float local_avg = sum / count;

    __shared__ float shared_sum[32][32];
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    shared_sum[ty][tx] = local_avg;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tx < s) {
            shared_sum[ty][tx] += shared_sum[ty][tx + s];
        }
        __syncthreads();
    }

    if (tx == 0) {
        float sum_all = 0.0f;
        for (int i = 0; i <= ty; ++i) {
            sum_all += shared_sum[i][0];
        }
        atomicAdd(result, sum_all);
    }
}
