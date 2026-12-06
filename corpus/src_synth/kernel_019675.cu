// task: ICP registration: solve for transformation (float, SVD on covariance).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points1: input point cloud 1 (float)
//         points2: input point cloud 2 (float)
//         numPoints: number of points in each cloud (int)
// bounds: points1 and points2 are at least numPoints * 3 elements
// launch: gridDim.x = blockDim.x, blockDim.y = blockDim.z = 1

extern "C" __global__ void kernel_entry(float* points1, float* points2, int numPoints) {
    __shared__ float s_points1[3];
    __shared__ float s_points2[3];

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPoints) {
        // Move synchronization before the writes
        __syncthreads();

        s_points1[0] = points1[idx * 3 + 0];
        s_points1[1] = points1[idx * 3 + 1];
        s_points1[2] = points1[idx * 3 + 2];

        s_points2[0] = points2[idx * 3 + 0];
        s_points2[1] = points2[idx * 3 + 1];
        s_points2[2] = points2[idx * 3 + 2];
    }
}
