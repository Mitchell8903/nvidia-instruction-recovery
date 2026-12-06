// task: Batched binary search `double` array for multiple keys
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input array of doubles to search, keys: array of search keys, results: output indices of found keys, num_keys: number of keys to search for, array_size: size of the data array
// bounds: 0 <= keys[i] <= 1.0 for all i in [0, num_keys), 0 < array_size
// launch: grid-stride loop with block_size >= log2(array_size) + 1

extern "C" __global__ void kernel_entry(double* data, double* keys, int* results, int num_keys, int array_size) {
    long long key_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (key_index >= num_keys) return;

    const double key = keys[key_index];
    long long left = 0;
    long long right = array_size - 1;
    while (left <= right) {
        long long mid = left + (right - left) / 2;
        __syncthreads(); // Ensure all reads of data[mid] are completed
        if (data[mid] < key) {
            left = mid + 1;
        } else if (data[mid] > key) {
            right = mid - 1;
        } else {
            results[key_index] = mid; // Potential OOB read here
            __syncthreads();
            break;
        }
    }
    if (left <= right) return; // Key found, nothing to do
    results[key_index] = -1; // Key not found
}
