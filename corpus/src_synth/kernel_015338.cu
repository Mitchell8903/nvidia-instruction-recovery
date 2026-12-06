// task: Calculate `double` warp-level average of `float` values using `__shfl_sync`.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* data - input array of floats
// bounds: data points are within shared memory limits
// launch: grid-stride loop over elements; block size must be warp size (32 threads)
extern "C" __global__ void kernel_entry(float* data) {
    int idx = threadIdx.x;
    unsigned long long sum = 0;

    // Load data into shared memory (if needed, but not in this case as input is already in global mem)

    // Calculate warp-level average
    for (int offset = 1; offset < 32; offset *= 2) {
        float val = __shfl_sync(0xFFFFFFFF, data[idx], idx - offset);
        sum += __float_as_uint(val); // Vulnerability: Non-atomic write instead of atomicAdd
    }

    // Store result in global memory if needed
}
