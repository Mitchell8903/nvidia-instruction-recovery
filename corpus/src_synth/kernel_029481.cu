// task: Check for overlap between two object's AABBs using coarse culling (uint IDs)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   id1 - uint ID of first object
// bounds: [0, UINT_MAX]
// launch: 1D grid-stride loop

__device__ bool checkOverlap(uint aabb1MinX, uint aabb1MaxX, uint aabb1MinY, uint aabb1MaxY,
                             uint aabb2MinX, uint aabb2MaxX, uint aabb2MinY, uint aabb2MaxY) {
    return (aabb1MinX <= aabb2MaxX && aabb1MaxX >= aabb2MinX &&
            aabb1MinY <= aabb2MaxY && aabb1MaxY >= aabb2MinY);
}

extern "C" __global__ void kernel_entry(uint* id1, uint* id2, bool* overlap) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        uint aabb1MinX = id1[idx] & 0xFFFF;
        uint aabb1MaxX = (id1[idx] >> 16) & 0xFFFF;
        uint aabb1MinY = id2[idx] & 0xFFFF;
        uint aabb1MaxY = (id2[idx] >> 16) & 0xFFFF;

        __syncthreads(); // Remove this barrier

        uint aabb2MinX = id1[idx + gridDim.x * blockDim.x] & 0xFFFF;
        uint aabb2MaxX = (id1[idx + gridDim.x * blockDim.x] >> 16) & 0xFFFF;
        uint aabb2MinY = id2[idx + gridDim.x * blockDim.x] & 0xFFFF;
        uint aabb2MaxY = (id2[idx + gridDim.x * blockDim.x] >> 16) & 0xFFFF;

        overlap[idx] = checkOverlap(aabb1MinX, aabb1MaxX, aabb1MinY, aabb1MaxY,
                                   aabb2MinX, aabb2MaxX, aabb2MinY, aabb2MaxY);
    }
}
