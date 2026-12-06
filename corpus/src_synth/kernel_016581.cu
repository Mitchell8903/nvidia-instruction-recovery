// task: Invalidate cached `struct Entity` data in shared memory based on global event timestamp
// injection_type: raw_data_race

#include <cuda_runtime.h>

struct Entity {
    char type;
    short id;
    int health;
    float position[3];
};

// args:   entities (pointer to array of Entity), num_entities (number of entities), event_timestamp (long long)
// bounds: entities is valid for 0 <= i < num_entities
// launch: grid-stride loop, shared memory size at least sizeof(Entity)

__device__ __forceinline__ void invalidate_entity(Entity& entity) {
    entity.health = -1; // Mark as invalid
}

extern "C" __global__ void kernel_entry(Entity* entities, int num_entities, long long event_timestamp) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_entities) return;

    Entity& entity = entities[idx];
    __syncthreads();

    // Invalidate entity based on event timestamp
    if (entity.position[0] == event_timestamp) {
        invalidate_entity(entity);
    }
}
