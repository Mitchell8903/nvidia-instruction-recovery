// task: Process `int` entity death event, removing `struct Entity` from `global memory` array and updating `int` counts.
// injection_type: safe

// args:   entities (global memory array of Entity structs), numEntities (size of entities array), entityID (int ID of entity to remove)
// bounds: numEntities is non-negative, 0 <= entityID < numEntities
// launch: grid-stride loop over entityID

#include <cuda_runtime.h>

__device__ struct Entity {
    int health;
    // other fields...
};

extern "C" __global__ void kernel_entry(Entity* entities, int numEntities, int entityID) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= entityID) {
        idx++;
    }

    while (idx < numEntities - 1) {
        entities[idx] = entities[idx + 1];
        __syncthreads();
        idx += blockDim.x * gridDim.x;
    }
}
