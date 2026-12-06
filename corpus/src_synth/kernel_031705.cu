// task: Load profile aggregation by ZIP code (summing individual loads, float)
// injection_type: safe

#include <cuda_runtime.h>

#define ZIP_CODE_SIZE 1024

// args:   loads       - input array of per-customer loads
//         zip_codes   - input array of customer zip codes
//         output      - output array of aggregated loads by zip code
// bounds: loads and zip_codes are of the same length, at least grid.x * block.x elements
// launch: grid.x * block.x >= max unique zip codes

__device__ void update_shared_memory(float* shared_loads, const int* shared_zip_codes, float* output, int zip_code) {
    if (zip_code < ZIP_CODE_SIZE) {
        atomicAdd(&output[zip_code], shared_loads[threadIdx.x]);
    }
}

extern "C" __global__ void kernel_entry(const float* loads, const int* zip_codes, float* output) {
    extern __shared__ float shared_loads[];
    extern __shared__ int shared_zip_codes[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    shared_loads[threadIdx.x] = 0.0f;
    shared_zip_codes[threadIdx.x] = zip_codes[idx];
    __syncthreads();

    update_shared_memory(shared_loads, shared_zip_codes, output, shared_zip_codes[threadIdx.x]);

    __syncthreads();
}
