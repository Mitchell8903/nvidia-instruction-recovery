// task: Check for collision using a simplified bounding box hierarchy (int8, small tree traversal).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   treeData - pointer to the flattened tree data in int8_t
//         nodeOffset - pointer to the offsets of nodes in int32_t
//         queryBox - bounding box of the query object as float4 (x, y, z, size)
// bounds: None
// launch: grid-stride loop over all nodes in the hierarchy

__device__ bool checkCollision(float x, float y, float z, float size) {
    return x < -size && x > size && y < -size && y > size && z < -size && z > size;
}

extern "C" __global__ void kernel_entry(const int8_t* treeData, const int32_t* nodeOffset, const float4 queryBox) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int start = nodeOffset[idx];
    int end = nodeOffset[idx + 1];

    for (int i = start; i <= end; ++i) { // Change '<' to '<=' to introduce OOB write
        float x = __ldg(&treeData[i*4]);
        float y = __ldg(&treeData[i*4+1]);
        float z = __ldg(&treeData[i*4+2]);
        float size = __ldg(&treeData[i*4+3]);

        if (checkCollision(x, y, z, size)) {
            // Collision detected
            __syncthreads();
            atomicAdd((int*)0, 1);
            __syncthreads();
            return;
        }
    }

    // No collision
}
