// task: Dynamic Contrast Enhanced MRI (DCE-MRI) reconstruction, float, pharmacokinetic model fitting
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculateR(int w, int h, int d, int x, int y, int z, float* data, float a, float b, float c) {
    long long idx = (long long)x + (long long)y * w + (long long)z * w * h;
    return data[idx] * exp(-a * b * c);
}

extern "C" __global__ void kernel_entry(float* dceData, int w, int h, int d, float a, float b, float c) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= w || y >= h || z >= d) return;

    __shared__ float sharedData[16][16][16];
    long long idx = (long long)x + (long long)y * w + (long long)z * w * h;
    sharedData[threadIdx.x][threadIdx.y][threadIdx.z] = calculateR(w, h, d, x, y, z, dceData, a, b, c);
    __syncthreads();

    // Perform a simple reduction to get the final result
    if (threadIdx.x > 0) sharedData[threadIdx.x][threadIdx.y][threadIdx.z] += sharedData[threadIdx.x - 1][threadIdx.y][threadIdx.z];
    __syncthreads();
    if (threadIdx.y > 0) sharedData[threadIdx.x][threadIdx.y][threadIdx.z] += sharedData[threadIdx.x][threadIdx.y - 1][threadIdx.z];
    __syncthreads();
    if (threadIdx.z > 0) sharedData[threadIdx.x][threadIdx.y][threadIdx.z] += sharedData[threadIdx.x][threadIdx.y][threadIdx.z - 1];
    __syncthreads();

    if (x == 0 && y == 0 && z == 0) {
        dceData[idx + 1] = sharedData[blockDim.x - 1][blockDim.y - 1][blockDim.z - 1]; // Out-of-bounds write
    }
}
