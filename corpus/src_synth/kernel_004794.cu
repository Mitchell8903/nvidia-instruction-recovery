// task: Linear search `int` array for first occurrence
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int linear_search(int *data, int size, int target) {
    for (long long i = threadIdx.x + blockIdx.x * blockDim.x; i < size; i += blockDim.x * gridDim.x) {
        if (data[i] == target) {
            return i;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int *data, int size, int target, int *result) {
    int idx = linear_search(data, size, target);
    result[0] = idx;  // Injected WAW data race
}
