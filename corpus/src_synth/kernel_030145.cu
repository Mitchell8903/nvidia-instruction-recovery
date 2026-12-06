// task: Find initial containing tetrahedron for a float point by jump-and-walk
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x, y, z - coordinates of the point to find tetrahedron for
// bounds: none (x, y, z are within valid floating-point range)
// launch: any

__device__ int findContainingTetrahedron(float x, float y, float z) {
    // Placeholder implementation
    return 0;
}

extern "C" __global__ void kernel_entry(float x, float y, float z, int *result) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid == 0) {
        result[1] = findContainingTetrahedron(x, y, z); // oob read
    }
}
