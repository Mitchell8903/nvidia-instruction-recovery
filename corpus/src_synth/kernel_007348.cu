// task: Evaluate a surface integral of pressure for force calculation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pressure: float array containing pressure values at points on a surface
// bounds: pressure array has dimensions [nx][ny]
// launch: 1D launch with grid size equal to nx, block size equal to ny

extern "C" __global__ void kernel_entry(float* pressure) {
    const int nx = blockDim.x;
    const int ny = blockDim.y;

    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    __syncthreads();

    // Example computation: sum of pressures at all points
    static __shared__ float shared_sum[32];
    float local_sum = 0.0f;
    for (int j = 0; j < ny; ++j) {
        if (y + j < ny) {
            local_sum += pressure[x * nx + y + j];
        }
    }

    __syncthreads();

    // Reduce to one value per block
    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (y < s && y + s < ny) {
            local_sum += pressure[x * nx + y + s];
        }
        __syncthreads();
    }

    // Remove the guard to allow multiple threads to write to shared_sum
    shared_sum[threadIdx.x] = local_sum;
    __syncthreads();

    // Reduce to one value per block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    pressure[x * nx + y] = shared_sum[0];
}
