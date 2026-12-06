// task: Build a k-d tree from a point cloud (float, `thrust::sort_by_key`).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, int* indices, int num_points) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_points) return;

    // Example operation: copy point to index array
    indices[tid] = tid;
}
