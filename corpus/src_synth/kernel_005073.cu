// task: Search `float` array using a bloom filter for existence check
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr: Input float array to search, size: Array size, key: Key to search for, result: Output boolean indicating if key exists
// bounds: arr is not null, size > 0, result is not null
// launch: Grid-stride loop over elements of arr
extern "C" __global__ void kernel_entry(float* arr, int size, float key, bool* result) {
    extern __shared__ char bloom_filter[];

    const int tid = threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    const long long idx = (long long)tid + (long long)stride * blockIdx.x;

    if (idx < size) {
        if (arr[idx] == key) {
            // Inject WAW data race by removing atomicity
            result[0] = true;
            return;
        }
    }

    __syncthreads();

    // Initialize bloom filter
    if (tid == 0) {
        for (int i = 0; i < blockDim.x; ++i) {
            bloom_filter[i] = 0;
        }
    }
    __syncthreads();

    // Set bloom filter bits based on key
    if (tid < size && arr[tid] == key) {
        int hash1 = ((int)key * 17) % blockDim.x;
        int hash2 = ((int)key * 37) % blockDim.x;
        bloom_filter[hash1] |= 1;
        bloom_filter[hash2] |= 1;
    }
    __syncthreads();

    // Check bloom filter for key presence
    if (tid < size && arr[tid] == key) {
        bool found = true;
        int hash1 = ((int)key * 17) % blockDim.x;
        int hash2 = ((int)key * 37) % blockDim.x;
        if ((bloom_filter[hash1] & 1) == 0 || (bloom_filter[hash2] & 1) == 0) {
            found = false;
        }
        // Inject WAW data race by removing atomicity
        result[0] = found;
    }

    __syncthreads();
}
