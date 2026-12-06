// task: Copy double population and apply a specific element-wise transformation.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src (input array), dst (output array), transform (transformation function)
// bounds: src and dst must have at least N elements, where N is the number of elements to process
// launch: grid-stride loop with block size up to 256

__device__ double transform(double value) {
    return value * 2.0; // Example transformation: multiply by 2
}

extern "C" __global__ void kernel_entry(const double* src, double* dst, long long N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double value = src[idx]; // Read from shared memory or global memory
    dst[idx] = transform(value); // Write to global memory
}
