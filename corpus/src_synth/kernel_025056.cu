// task: Hierarchical: Initialize each point as a singleton cluster
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points (float*): Pointer to the array of points.
// bounds: points is allocated with enough space for N points, N > 0.
// launch: Kernel will be launched with at least one block and one thread.

__device__ __forceinline__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(float* points, int N, int* cluster_ids) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // oob read vulnerability
        cluster_ids[idx] = idx;
    }
}
