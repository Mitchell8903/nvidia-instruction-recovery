// task: K-Means: Calculate Jaccard index between two sets of cluster assignments
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* clusterAssignments1,  // args: Pointer to the first set of cluster assignments
    const int* clusterAssignments2,  // args: Pointer to the second set of cluster assignments
    int numElements,                 // args: Number of elements in the cluster assignments
    float* jaccardIndex              // args: Output variable for the Jaccard index
) {
    __shared__ int sharedClusterAssignments1[256];
    __shared__ int sharedClusterAssignments2[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numElements) {
        sharedClusterAssignments1[tid] = clusterAssignments1[idx];
        sharedClusterAssignments2[tid] = clusterAssignments2[idx];
    } else {
        sharedClusterAssignments1[tid] = -1;
        sharedClusterAssignments2[tid] = -1;
    }

    __syncthreads();

    int intersection = 0;
    int union_ = 0;

    for (int i = 0; i < blockDim.x && idx + i < numElements; ++i) {
        if (sharedClusterAssignments1[i] == sharedClusterAssignments2[i]) {
            intersection++;
        }
        union_++;
    }

    __syncthreads();

    float localJaccardIndex = static_cast<float>(intersection) / union_;

    int warpSize = 32;
    if (tid % warpSize < warpSize - 1) {
        localJaccardIndex += __shfl_xor_sync(0xffffffff, localJaccardIndex, 1);
        localJaccardIndex += __shfl_xor_sync(0xffffffff, localJaccardIndex, 2);
        localJaccardIndex += __shfl_xor_sync(0xffffffff, localJaccardIndex, 4);
        localJaccardIndex += __shfl_xor_sync(0xffffffff, localJaccardIndex, 8);
        localJaccardIndex += __shfl_xor_sync(0xffffffff, localJaccardIndex, 16);
    }

    if (tid == 0) {
        jaccardIndex[blockIdx.x] = localJaccardIndex / warpSize;
    }
}
