// task: JFA using `__popc` to determine jump distance based on iteration.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input array, size: number of elements in data
// bounds: 0 <= i < size for all accesses
// launch: gridDim.x * blockDim.x >= size

__device__ int jump_distance(int idx, const char* data) {
    int dist = __popc(data[idx]);
    return max(1, min(dist, (int)(sizeof(char)*8)));
}

extern "C" __global__ void kernel_entry(const char* data, char* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int dist = jump_distance(idx, data);
    for (int i = 0; i < size; i += dist) {
        output[idx] = data[i]; // Removed atomicAdd and conditional check
        __syncthreads();
    }
}
