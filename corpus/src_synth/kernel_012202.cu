// task: Deduplicate an `int8` array in-place.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   array: int8_t* - Input/output array to deduplicate
// bounds: 0 <= len <= 1024
// launch: gridDim.x * blockDim.x >= len, blockDim.x > 1

__device__ __forceinline__
int8_t* find_next_unique(int8_t* start, int8_t* end) {
    for (int8_t* p = start + 1; p < end; ++p) {
        if (*p != *start) return p;
    }
    return end;
}

extern "C" __global__ void kernel_entry(int8_t* array, size_t len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    int8_t value = array[idx];
    for (int i = 1; i < len / blockDim.x; ++i) {
        __syncthreads();
        if (threadIdx.x == 0) {
            int8_t* next_unique = find_next_unique(array + idx, array + len);
            if (next_unique != array + len) {
                value = *next_unique;
            }
        }
        __syncthreads();

        if (idx >= i * blockDim.x && idx < (i + 1) * blockDim.x) {
            if (threadIdx.x % 2 == 0) {  // Introduce barrier divergence
                array[idx] = value;
            }
        }
    }
}
