// task: Filter edges with float weights less than a threshold
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input array of float weights; n: number of elements
// bounds: n > 0, valid indices [0..n-1]
// launch: grid-stride loop, one thread per element

__device__ void filter_edges(float* data, int n, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n && data[idx] < threshold) { // Change to allow out-of-bounds read
        data[idx] = 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* data, int n, float threshold) {
    filter_edges(data, n, threshold);
}
