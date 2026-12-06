// task: Calculate the Euclidean distance between N pairs of 3D points (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out, const float* p1, const float* p2, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float dx = p1[idx * 3] - p2[idx * 3];
    float dy = p1[idx * 3 + 1] - p2[idx * 3 + 1];
    float dz = p1[idx * 3 + 2] - p2[idx * 3 + 2];

    if (threadIdx.x < 16) __syncthreads();

    out[idx] = sqrtf(dx * dx + dy * dy + dz * dz);
}
