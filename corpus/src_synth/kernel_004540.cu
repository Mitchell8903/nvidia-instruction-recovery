// task: Stable sort `int` array using `thrust::stable_sort` equivalent kernel (internal details)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr - input array to sort, n - number of elements in the array
// bounds: arr is not empty (n > 0)
// launch: grid-stride loop with each thread sorting a single element

__device__ void stable_sort_step(int* arr, int i, int j) {
    if (i < j && arr[i] > arr[j]) {
        int temp = arr[i];
        arr[i] = arr[j];
        arr[j] = temp;
    }
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        for (long long i = idx; i < n; i += blockDim.x * gridDim.x) {
            stable_sort_step(arr, i, idx);
        }
    }
}
