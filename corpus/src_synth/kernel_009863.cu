// task: Search a spectral library using `int8` encoded intensities and `__shfl_down_sync` (int8, `__shfl_down_sync`)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* library, int8_t* query, int32_t library_size, int32_t query_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= query_size) return;

    int32_t min_dist = 127; // Maximum possible distance for int8
    for (int i = 0; i < library_size; ++i) {
        int8_t dist = 0;
        for (int j = 0; j < 3; ++j) { // Assuming each entry is a 3-element vector
            dist += abs(library[i * 3 + j] - query[idx * 3 + j]);
        }
        min_dist = __shfl_down_sync(0xFFFFFFFF, dist, 1);
        if (min_dist < dist) {
            break;
        }
    }

    // Store result in global memory
    extern __shared__ int8_t shared_min_dist[];
    shared_min_dist[threadIdx.x] = min_dist;
    // Removed __syncthreads()

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_min_dist[threadIdx.x] += shared_min_dist[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        query[idx * 2 + 1] = shared_min_dist[0]; // Store distance in global memory
    }
}
