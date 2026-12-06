// task: JFA initialization for sparse site data (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   nSites: number of sites, h_data: pointer to host data array
// bounds: nSites > 0, h_data is valid on host
// launch: grid-stride loop over all sites

__device__ float safe_div(float a, float b) {
    return (b == 0.0f) ? 0.0f : a / b;
}

extern "C" __global__ void kernel_entry(int nSites, const float* h_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds guard
    // if (idx >= static_cast<long long>(nSites)) return;

    float value = h_data[idx]; // Shift read index by +1
    float result = safe_div(value, 1.0f); // Example operation: normalize

    __syncthreads(); // Ensure all reads are completed before writing
    // Assuming shared memory is used for reduction or other operations
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = result;
    __syncthreads();

    // Perform reduction if needed, otherwise write directly to global memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        // Write the result back to global memory or shared buffer
        extern __shared__ float output[];
        output[blockIdx.x] = s_data[0];
    }
}
