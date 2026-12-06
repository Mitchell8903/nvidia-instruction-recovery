// task: Cardinality of a sorted long long array with shared memory counting.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr (input array), n (number of elements in the array)
// bounds: arr is sorted, n > 0
// launch: grid-stride loop

__device__ int find_cardinality(const long long* arr, int n) {
    __shared__ long long s_arr[256];
    
    if (threadIdx.x < n) {
        s_arr[threadIdx.x] = arr[threadIdx.x]; // Removed atomicAdd
    }
    __syncthreads();
    
    int count = 0;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        if (i > 0 && s_arr[i] == s_arr[i - 1]) continue;
        count++;
    }
    __syncthreads();
    
    return count;
}

extern "C" __global__ void kernel_entry(const long long* arr, int n, int* result) {
    *result = find_cardinality(arr + blockIdx.x * blockDim.x, min(n - blockIdx.x * blockDim.x, blockDim.x));
}
