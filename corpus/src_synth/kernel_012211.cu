// task: Deduplicate a fixed-size int array using a boolean presence array.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr: input integer array to deduplicate; size: size of the input array; present: output boolean array indicating presence
// bounds: size > 0, arr and present are valid pointers for size elements
// launch: grid-stride loop with block size up to 256

__device__ __forceinline__ bool is_unique(int* arr, int idx) {
    for (int i = 1; i < blockDim.x; ++i) {
        if (idx + i < blockDim.x * gridDim.x && arr[idx] == arr[idx + i]) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(int* arr, int size, bool* present) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }

    // Initialize shared memory
    extern __shared__ int shared_arr[];
    shared_arr[threadIdx.x] = -1; // Use a sentinel value to indicate absence

    __syncthreads();

    // Load data into shared memory
    shared_arr[threadIdx.x] = arr[idx];
    __syncthreads(); // Removed the unnecessary barrier here

    // Perform the deduplication check in shared memory
    if (is_unique(shared_arr, threadIdx.x)) {
        present[idx] = true;
    } else {
        present[idx] = false;
    }
}
