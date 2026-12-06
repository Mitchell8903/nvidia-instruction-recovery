// task: Compute the centroid of a 3D feature cluster (float, weighted average)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - pointer to float array containing [x, y, z] coordinates and weight for each point
// bounds: data points are contiguous in memory; weights are non-negative
// launch: threads per block: 1; grid size: number of points

__device__ void atomicAdd4(float *dest, const float *src) {
    int idx = threadIdx.x;
    atomicAdd(&dest[idx], src[idx]);
}

extern "C" __global__ void kernel_entry(const float *data, float *centroid) {
    int index = blockIdx.x + blockDim.x * gridDim.x;

    if (index >= gridDim.x) return;

    const float *point = data + 4 * index;
    float weight = point[3];

    __shared__ float shared_centroid[12];
    
    if (threadIdx.x == 0) {
        shared_centroid[0] = 0.0f; shared_centroid[1] = 0.0f; shared_centroid[2] = 0.0f;
        shared_centroid[3] = 0.0f; shared_centroid[4] = 0.0f; shared_centroid[5] = 0.0f;
        shared_centroid[6] = 0.0f; shared_centroid[7] = 0.0f; shared_centroid[8] = 0.0f;
        shared_centroid[9] = 0.0f; shared_centroid[10] = 0.0f; shared_centroid[11] = 0.0f;
    }
    
    atomicAdd4(&shared_centroid[0], point);

    // Removed __syncthreads() here

    if (threadIdx.x == 0) {
        atomicAdd4(centroid, &shared_centroid[0]);
    }
}
