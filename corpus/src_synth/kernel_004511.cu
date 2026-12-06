// task: Quick sort small sub-arrays per warp using shuffle operations (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input array to sort, n - number of elements in array
// bounds: n > 0 and is a power of two
// launch: grid size should be 1, block size should be a power of two and equal to or less than n

extern "C" __global__ void kernel_entry(int* arr, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Load data into shared memory
    extern __shared__ int sarr[];
    sarr[tid] = arr[bid * blockDim.x + tid];
    __syncthreads();

    // Perform bubble sort within the warp
    for (int i = 0; i < 5; ++i) { // Assuming n is a power of two and <= 32
        if (tid >= i) {
            int j = tid ^ (1 << i);
            if (j < blockDim.x) {
                if (sarr[tid] > sarr[j]) {
                    sarr[tid] = sarr[j]; // WAW race: multiple threads write to the same address
                    sarr[j] = sarr[tid];
                }
            }
        }
    }

    // Write back to global memory
    arr[bid * blockDim.x + tid] = sarr[tid];
}
