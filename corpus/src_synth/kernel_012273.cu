// task: Membership test for int using a Bloom filter.
// injection_type: waw_data_race

// args:   elements: pointer to input array of integers
// bounds: elements points to a valid array with at least n_elements elements
// launch: grid size and block size must be chosen such that (n_elements + blockDim.x - 1) / blockDim.x <= gridDim.x

#include <cuda_runtime.h>

__device__ __forceinline__ bool hash(int key, int seed, int max_index) {
    return ((key * seed + seed) % max_index);
}

extern "C" __global__ void kernel_entry(const int* elements, const int n_elements, const int max_index, int* result) {
    extern __shared__ int bloom_filter[];
    
    if (threadIdx.x >= max_index) return;
    bloom_filter[threadIdx.x] = 0; // WAW race introduced here
    __syncthreads();
    
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_elements; i += blockDim.x * gridDim.x) {
        int key = elements[i];
        if ((hash(key, 17, max_index)) && (hash(key, 31, max_index))) {
            bloom_filter[hash(key, 17, max_index)] |= 1 << hash(key, 31, max_index);
        }
    }
    
    __syncthreads();
    
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_elements; i += blockDim.x * gridDim.x) {
        int key = elements[i];
        if ((hash(key, 17, max_index)) && (hash(key, 31, max_index))) {
            if (!(bloom_filter[hash(key, 17, max_index)] & (1 << hash(key, 31, max_index)))) {
                result[i] = -1;
                return; // Early exit for non-membership
            }
        } else {
            result[i] = -1;
            return; // Early exit for non-membership
        }
    }
    
    __syncthreads();
    
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_elements; i += blockDim.x * gridDim.x) {
        if (result[i] == -1) continue;
        
        int key = elements[i];
        result[i] = 0;
        bool is_member = true;
        
        for (int seed = 23; seed <= 47; seed += 2) {
            if (!(bloom_filter[hash(key, seed, max_index)] & (1 << hash(key, seed + 2, max_index)))) {
                is_member = false;
                break;
            }
        }
        
        result[i] = is_member ? 1 : -1;
    }
}
