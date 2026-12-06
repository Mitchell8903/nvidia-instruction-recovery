// task: Binary search `float` array for equal range (lower and upper bounds)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* arr - input array to search
//         int n      - number of elements in the array
//         float key  - value to search for
//         int* lbound- pointer to store the lower bound index (inclusive)
//         int* ubound- pointer to store the upper bound index (exclusive)
// bounds: n > 0, arr is sorted in ascending order
// launch: grid-stride loop with block size 1
extern "C" __global__ void kernel_entry(float* arr, int n, float key, int* lbound, int* ubound) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Binary search for lower bound
    int low = 0, high = n - 1;
    while (low < high) {
        int mid = (low + high) / 2;
        if (arr[mid] < key) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    *lbound = arr[low] == key ? low : -1;

    // Binary search for upper bound
    low = 0, high = n - 1;
    while (low < high) {
        int mid = (low + high) / 2;
        if (arr[mid] <= key) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    *ubound = arr[high] == key ? high : -1;

    // Ensure bounds are set correctly
    *lbound = max(*lbound, -1);
    *ubound = min(*ubound, n);
}
