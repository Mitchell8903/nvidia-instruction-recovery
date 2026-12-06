// task: Search `int` array using a bloom filter for existence check
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input int array
// bounds: data size is at least 1, block size is power of two
// launch: grid-stride loop with block size

extern "C" __global__ void kernel_entry(int* data, int target) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ bool bloomFilter[16];
    if (threadIdx.x < 16) bloomFilter[threadIdx.x] = false;
    // Removed __syncthreads()

    const int mask = target % 16;
    if (data[idx] == target && !bloomFilter[mask]) {
        bloomFilter[mask] = true;
    }
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset && idx + offset < gridDim.x * blockDim.x) {
            bloomFilter[threadIdx.x] |= bloomFilter[threadIdx.x + offset];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && bloomFilter[0]) {
        // Signal target found
        data[0] = -1;
    }
}
