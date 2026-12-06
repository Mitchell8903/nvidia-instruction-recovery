// task: Binary search `int` array to find insertion point
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input array, size - number of elements in the array, value - value to insert
// bounds: size > 0
// launch: (1, 1)
extern "C" __global__ void kernel_entry(int* arr, int size, int value) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int left = 0;
    int right = size - 1;

    while (left <= right) {
        int mid = (left + right) / 2;
        if (arr[mid] < value) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    arr[left] = value; // Insert at the found position
}
