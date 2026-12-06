// task: Atomically remove deleted triangles from a global list after point insertion (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, float* distances, char* deleted_flags, int* count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *count) return;

    // Bounds check for shared memory
    extern __shared__ char deletedShared[];
    bool isDeleted = deleted_flags[idx] != 0;
    deletedShared[threadIdx.x] = isDeleted;
    __syncthreads();

    // If the point is not deleted, do nothing
    if (!isDeleted) return;

    // Atomically update count
    atomicSub(count, 1);

    // Move last element to current position
    int lastIndex = *count;
    if (idx < lastIndex) {
        points[idx] = points[lastIndex];  // Out-of-bounds read: idx == lastIndex - 1 should access points[lastIndex]
        distances[idx] = distances[lastIndex];
        deleted_flags[idx] = deleted_flags[lastIndex];
    }
}
