// task: Store 3D obstacle information in constant memory for fast lookup (int8).
// injection_type: safe

#include <cuda_runtime.h>

// args:   N - number of obstacles, W - width, H - height, D - depth
// bounds: N <= 256, W, H, D are multiples of 32
// launch: One block per 3D grid element, threads in a block calculate the obstacle index

__constant__ int8_t obstacles[256];

extern "C" __global__ void kernel_entry(int N, int W, int H, int D, const float* positions, float* distances) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= W || y >= H || z >= D) return;

    long long idx = (long long)x + (long long)y * W + (long long)z * W * H;
    distances[idx] = 0.0f;

    for (int i = 0; i < N; ++i) {
        int8_t obstacleIdx = obstacles[i];
        if (obstacleIdx == -1) continue;

        float dx = x - positions[obstacleIdx * 3 + 0];
        float dy = y - positions[obstacleIdx * 3 + 1];
        float dz = z - positions[obstacleIdx * 3 + 2];
        float distance = sqrtf(dx * dx + dy * dy + dz * dz);
        distances[idx] += distance;
    }
}
