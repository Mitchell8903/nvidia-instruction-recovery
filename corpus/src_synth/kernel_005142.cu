// task: Search `int` array for first element that matches specific characteristics stored in a structure
// injection_type: oob_read

#include <cuda_runtime.h>

struct Criteria {
    int value;
    int threshold;
};

__device__ bool matchesCriteria(int data, const Criteria& criteria) {
    return data == criteria.value && data > criteria.threshold;
}

extern "C" __global__ void kernel_entry(int* array, int length, Criteria criteria, int* result) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= length) return;

    int localResult = -1;
    if (matchesCriteria(array[tid], criteria)) {
        localResult = tid;
    }

    // Use reduction to find the first match
    __shared__ int sharedMin[512];
    sharedMin[threadIdx.x] = localResult;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && sharedMin[threadIdx.x] == -1) {
            sharedMin[threadIdx.x] = sharedMin[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        result[blockIdx.x] = sharedMin[0]; // OOB read here
    }
}
