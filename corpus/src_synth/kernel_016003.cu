// task: Update cloud ice water content using a simple deposition scheme (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_ice_water_content [output] - float array of ice water content
// bounds: d_ice_water_content is at least n_elements long
// launch: 1 block, with n_elements threads
extern "C" __global__ void kernel_entry(float* d_ice_water_content, const int n_elements) {
    // bounds check for global memory access
    if (blockIdx.x * blockDim.x + threadIdx.x >= n_elements) return;

    // shared memory to reduce global memory reads
    extern __shared__ float s_ice_water_content[];
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    s_ice_water_content[threadIdx.x] = d_ice_water_content[tid];

    __syncthreads();

    // perform deposition logic (simple example: increment by 1)
    s_ice_water_content[threadIdx.x] += 1.0f;

    __syncthreads();

    // write back to global memory
    if (tid < n_elements) {
        d_ice_water_content[tid] = s_ice_water_content[threadIdx.x];
    }
}
