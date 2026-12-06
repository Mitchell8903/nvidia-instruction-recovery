// task: Update agent visual field based on object detection (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   agent_id (int), num_objects (int), object_ids (int*), object_distances (float*), visual_field (float*)
// bounds: 0 <= agent_id < gridDim.x, 0 <= object_id < num_objects
// launch: Each block processes one agent

extern "C" __global__ void kernel_entry(int agent_id, int num_objects, const int* object_ids, const float* object_distances, float* visual_field) {
    int object_id = blockIdx.x;
    
    if (object_id >= num_objects) return;

    // Bounds check
    if (agent_id < 0 || agent_id >= gridDim.x) return;

    // Calculate distance to object
    float distance_to_object = object_distances[object_id];

    // Update visual field based on distance
    if (distance_to_object < 10.0f) {
        visual_field[agent_id] = 0.5f * distance_to_object;  // Non-atomic write
    } else {
        visual_field[agent_id] = 0.0f;
    }
}
