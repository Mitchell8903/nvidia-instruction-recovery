// task: Ternary search `double` array for maximum of a unimodal function
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr - input array to search, len - length of the array
// bounds: arr is non-empty, len >= 1
// launch: grid stride loop, each thread searches a segment

__device__ double ternary_search(double* arr, long long len) {
    long long left = 0;
    long long right = len - 1;
    
    while (right - left > 3) {
        long long two_thirds = left + 2 * (right - left) / 3;
        double val_left = arr[left];
        double val_two_thirds = arr[two_thirds];
        double val_right = arr[right];

        if (val_left < val_two_thirds && val_two_thirds > val_right) {
            left = two_thirds;
        } else {
            right = two_thirds - 1;
        }
    }

    long long max_index = left;
    for (long long i = left; i <= right; ++i) {
        if (arr[i] > arr[max_index]) {
            max_index = i;
        }
    }

    return arr[max_index];
}

extern "C" __global__ void kernel_entry(double* arr, double* result, long long len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x / 4) { // Ensure we cover the entire array
        result[idx] = ternary_search(&arr[idx * 4], min(4LL, len - idx * 4));
    }
}
