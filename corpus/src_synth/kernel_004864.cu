// task: Batched binary search `float` array for lower bound of multiple keys
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr[0:n]: input float array, keys[0:m]: keys to search for, res[0:m]: result indices
// bounds: n > 0, m > 0
// launch: (m + blockDim.x - 1) / blockDim.x blocks of at least 1 thread each

extern "C" __global__ void kernel_entry(float* arr, float* keys, int* res, int n, int m) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int key_idx = bid * blockDim.x + tid;

    if (key_idx >= m) return;

    float key = keys[key_idx];
    int low = 0;
    int high = n - 1;

    while (low <= high) {
        int mid = low + (high - low) / 2;
        if (arr[mid] < key) {
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }

    res[key_idx] = low;  // Race condition: multiple threads may write to the same address
}
