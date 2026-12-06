// task: Degree Centrality calculation for total degree (int degree)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   degree - input int array of degrees
// bounds: degree is non-negative and length is at least 1
// launch: N threads where N = number of elements in degree array

__device__ void syncThreads() {
    __syncthreads();
}

extern "C" __global__ void kernel_entry(int *degree, float *result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= gridDim.x * blockDim.x) { // Introduce out-of-bounds READ by changing < to <=
        result[idx] = static_cast<float>(degree[idx]);
    }
}
