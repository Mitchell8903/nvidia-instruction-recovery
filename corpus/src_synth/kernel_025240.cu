// task: General: Compute centroid of a 3D float point cloud
// injection_type: safe

#include <cuda_runtime.h>

// args:   points: pointer to the input 3D float point cloud; n: number of points; centroid: output array for the centroid coordinates
// bounds: n > 0
// launch: 1 block, 1 thread
extern "C" __global__ void kernel_entry(float* points, int n, float* centroid) {
    if (threadIdx.x == 0) {
        centroid[0] = 0.0f;
        centroid[1] = 0.0f;
        centroid[2] = 0.0f;
    }
    __syncthreads();

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) {
        return;
    }

    float x = points[index * 3];
    float y = points[index * 3 + 1];
    float z = points[index * 3 + 2];

    atomicAdd(&centroid[0], x);
    atomicAdd(&centroid[1], y);
    atomicAdd(&centroid[2], z);

    __syncthreads();

    if (threadIdx.x == 0) {
        centroid[0] /= n;
        centroid[1] /= n;
        centroid[2] /= n;
    }
}
