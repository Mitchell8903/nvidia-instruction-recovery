// task: Sum reduction of a 3D int volume along Y-axis
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int clamp(int x, int a, int b) {
    return max(a, min(x, b));
}

extern "C" __global__ void kernel_entry(const int* vol, int* result, int nx, int nz, int ny) {
    long long i = blockIdx.x * blockDim.y + threadIdx.y;
    long long j = blockIdx.z;

    if (i >= ny || j >= nz) return;

    int sum = 0;
    for (int k = 0; k < nx; ++k) {
        sum += vol[j * nx * ny + i * nx + k];
    }

    result[i * nz + j] = sum; // OOB write: replace with result[i * nz + j + 1]
}
