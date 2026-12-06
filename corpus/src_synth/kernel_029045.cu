// task: ICP SVD step for rigid transformation (float3, shared memory for centroids)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float3* points - input point cloud, int nPoints - number of points, float3* centroid - output centroid
// bounds: nPoints >= 1
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float3* points, int nPoints, float3* centroid) {
    extern __shared__ float sharedMem[];

    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nPoints) {
        // Load point to shared memory
        float3 point = points[idx];
        sharedMem[tid] = point.x;
        // __syncthreads();  // Removed barrier

        // Calculate centroid in shared memory
        for (int i = 1; i <= tid; ++i) {
            sharedMem[tid] += sharedMem[tid - i];
        }
        __syncthreads();

        if (tid == blockDim.x - 1) {
            centroid[0].x += sharedMem[blockDim.x - 1];
        }
    }

    // __syncthreads();  // Removed barrier

    if (tid == 0) {
        // Normalize centroid
        centroid[0].x /= nPoints;
    }
}
