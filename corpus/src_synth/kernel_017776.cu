// task: Generate a 2D height map from a point cloud (float, atomicMax).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pointCloud: input point cloud data (float), Nx3, [0, 1)
//         heights: output height map (float), MxN, [0, 1)
// bounds: N > 0, M > 0, pointCloud[i] in [0, 1) where i < N*3
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= M

__device__ float getDistance(float2 p1, float2 p2) {
    return sqrtf((p1.x - p2.x) * (p1.x - p2.x) + (p1.y - p2.y) * (p1.y - p2.y));
}

extern "C" __global__ void kernel_entry(float* pointCloud, float* heights, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float2 point = {pointCloud[idx * 3], pointCloud[idx * 3 + 1]};
        for (int j = 0; j < M; ++j) {
            heights[j * N + idx] = getDistance(point, {static_cast<float>(j), 0.0f});
        }
    }
}
