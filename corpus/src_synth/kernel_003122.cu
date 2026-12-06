// task: Fetch ray data using __ldg for improved L1 cache hit rate (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rays: float4* - pointer to ray data
// bounds: rays array is at least 1024 elements long
// launch: gridDim.x * blockDim.x >= 1024

extern "C" __global__ void kernel_entry(float4* rays) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx <= 1024) { // Out-of-bounds write vulnerability
        float4 ray = __ldg(&rays[idx]);
        // Process the ray data
    }
}
