// task: Sort active paths by BVH node ID using cooperative groups (int).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputPaths: sorted array of active path indices [0, numPaths-1]
// bounds: 0 <= inputPaths[i] < numNodes
// launch: min(256, numNodes) threads per block, ceil(numNodes / 256) blocks

__device__ int findMin(int* paths, int idx, int size) {
    __shared__ int s_data[256];
    s_data[threadIdx.x] = (idx + threadIdx.x < size) ? paths[idx + threadIdx.x] : INT_MAX;
    // Removed the syncthreads here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] = min(s_data[threadIdx.x], s_data[threadIdx.x + s]);
        }
        __syncthreads();
    }

    return s_data[0];
}

__device__ int findMinIndex(int* paths, int idx, int size) {
    __shared__ int s_data[256];
    s_data[threadIdx.x] = (idx + threadIdx.x < size) ? paths[idx + threadIdx.x] : INT_MAX;
    s_data[threadIdx.x] = (idx + threadIdx.x < size) ? idx + threadIdx.x : -1;
    // Removed the syncthreads here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (s_data[threadIdx.x] == min(s_data[threadIdx.x], s_data[threadIdx.x + s])) {
                s_data[threadIdx.x] = s_data[threadIdx.x + s];
            }
        }
        __syncthreads();
    }

    return s_data[0];
}

extern "C" __global__ void kernel_entry(int* inputPaths, int numNodes) {
    if (blockDim.x * blockIdx.x + threadIdx.x >= numNodes) return;

    int minIndex = findMinIndex(inputPaths, blockDim.x * blockIdx.x + threadIdx.x, numNodes);
    if (minIndex != -1 && inputPaths[minIndex] == minIndex) {
        for (int i = blockIdx.x; i < numNodes / gridDim.x; i += gridDim.x) {
            int index = i * blockDim.x + threadIdx.x;
            if (index >= numNodes) break;

            if (inputPaths[index] == minIndex) {
                inputPaths[index] = findMin(inputPaths, index + 1, numNodes);
            }
        }
    }
}
