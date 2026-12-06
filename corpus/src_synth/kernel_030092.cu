// task: Compact a list of active integer triangle indices
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define MAX_BLOCKS 1024
#define MAX_THREADS 256

extern "C" __global__ void kernel_entry(int* input, int* output, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    int triangleIndex = input[idx];
    if (triangleIndex < 0 || triangleIndex >= length) return;

    __shared__ int sharedTriangle[MAX_THREADS];
    sharedTriangle[threadIdx.x] = triangleIndex; // Removed atomicAdd/atomicExch/atomicCAS
    __syncthreads();

    for (int i = threadIdx.x; i < MAX_THREADS; i += blockDim.x) {
        output[i] = sharedTriangle[i % MAX_THREADS]; // Removed if (threadIdx.x == 0)
    }
}
