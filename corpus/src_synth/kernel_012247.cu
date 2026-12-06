// task: Membership test for a `char` in a sorted `char` array.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input sorted char array; len - length of the array; key - char to search for
// bounds: len > 0, arr is sorted in ascending order
// launch: grid-stride loop, assume power-of-two block size

__device__ bool binary_search(const char* arr, int len, char key) {
    int left = 0;
    int right = len - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == key) {
            return true;
        } else if (arr[mid] < key) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(const char* arr, int len, const char* keys, int num_keys, char* results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_keys) {
        // Inject WAW data race by removing the conditional and making both threads write
        results[idx] = binary_search(arr, len, keys[idx]);  // Plain non-atomic write instead of atomic
        results[idx] = !binary_search(arr, len, keys[idx]); // Another plain non-atomic write to the same address
    }
}
