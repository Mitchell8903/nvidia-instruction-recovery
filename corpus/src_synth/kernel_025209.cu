// task: General: Compute adjusted Rand index for two sets of int cluster assignments
// injection_type: safe

#include <cuda_runtime.h>

// args:   cluster1: first set of int cluster assignments, size: number of elements
// bounds: cluster1 is a valid pointer to an array of at least size integers
// launch: gridDim.x * blockDim.x >= size

__device__ int count_matches(int* cluster1, int* cluster2, int idx) {
    int matches = 0;
    for (int j = 0; j < idx; ++j) {
        if (cluster1[j] == cluster1[idx] && cluster2[j] == cluster2[idx]) {
            ++matches;
        }
    }
    return matches;
}

__device__ int count_mismatches(int* cluster1, int* cluster2, int idx) {
    int mismatches = 0;
    for (int j = 0; j < idx; ++j) {
        if ((cluster1[j] == cluster1[idx] && cluster2[j] != cluster2[idx]) ||
            (cluster1[j] != cluster1[idx] && cluster2[j] == cluster2[idx])) {
            ++mismatches;
        }
    }
    return mismatches;
}

extern "C" __global__ void kernel_entry(int* cluster1, int* cluster2, long long size, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int matches = count_matches(cluster1, cluster2, idx);
    int mismatches = count_mismatches(cluster1, cluster2, idx);

    __shared__ float shared_result[32];
    shared_result[threadIdx.x] = (float)(matches + mismatches);
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_result[threadIdx.x] += shared_result[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_result[0]);
    }
}
