// task: Detect and fix T-junctions in a quad mesh (uint indices)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   quadIndices: input quad indices array
// bounds: quadIndices is a valid device pointer, each element is a 4-element index tuple
// launch: grid size and block size to cover all elements of quadIndices

__device__ bool isValidTJunction(uint* quadIndices, uint idx) {
    uint* q = quadIndices + 4 * idx;
    uint v0 = q[0];
    uint v1 = q[1];
    uint v2 = q[2];
    uint v3 = q[3];

    return (v0 != v1 && v0 != v2 && v0 != v3 &&
            v1 != v2 && v1 != v3 &&
            v2 != v3);
}

extern "C" __global__ void kernel_entry(uint* quadIndices, bool* isValid) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    isValid[idx] = isValidTJunction(quadIndices, idx); // Removed if (threadIdx.x == 0)
}
