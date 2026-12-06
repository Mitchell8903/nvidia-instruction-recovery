// task: Quick sort (parallel partitioning) for unsigned long long integers
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr - input array to be sorted, n - number of elements in the array
// bounds: arr is a pointer to an array of at least n unsigned long long integers
// launch: grid size and block size must be such that block_size * grid_size >= n

extern "C" __global__ void kernel_entry(unsigned long long* arr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned long long pivot = arr[n / 2];
        int i = -1, j = n;
        while (true) {
            do { i++; } while (arr[i] < pivot);
            // Removed __syncthreads() here
            do { j--; } while (arr[j] > pivot);
            if (i >= j) break;
            unsigned long long temp = arr[i];
            arr[i] = arr[j];
            arr[j] = temp;
        }
    }
}
