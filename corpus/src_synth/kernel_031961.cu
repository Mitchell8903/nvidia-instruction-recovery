// task: Update vehicle states using shared memory for neighbor vehicle prediction (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *vehicle_states - pointer to vehicle states array
// bounds: each thread index corresponds to a vehicle state, 0 <= idx < num_vehicles
// launch: 1D grid with number of blocks equal to the number of vehicles

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float *vehicle_states) {
    int idx = threadIdx.x;
    if (idx >= blockDim.x) return;

    float current_x = vehicle_states[idx * 4];
    float current_y = vehicle_states[idx * 4 + 1];
    float current_speed = vehicle_states[idx * 4 + 2];
    float current_angle = vehicle_states[idx * 4 + 3];

    extern __shared__ float shared_distances[];
    int s_idx = threadIdx.x;
    shared_distances[s_idx] = -1.0f; // Initialize with an invalid value
    // Removed __syncthreads();

    for (int j = 0; j < blockDim.x; ++j) {
        if (idx == j) continue;
        float neighbor_x = vehicle_states[j * 4];
        float neighbor_y = vehicle_states[j * 4 + 1];
        float neighbor_speed = vehicle_states[j * 4 + 2];
        float neighbor_angle = vehicle_states[j * 4 + 3];

        if (distance(current_x, current_y, neighbor_x, neighbor_y) < 10.0f) {
            shared_distances[s_idx] = distance(current_x, current_y, neighbor_x, neighbor_y);
            // Removed __syncthreads();
            break;
        }
    }

    float min_distance = -1.0f;
    for (int k = 0; k < blockDim.x; ++k) {
        if (shared_distances[k] >= 0.0f && shared_distances[k] < min_distance || min_distance == -1.0f) {
            min_distance = shared_distances[k];
        }
    }

    __syncthreads();

    float predicted_speed = current_speed;
    if (min_distance > 5.0f && min_distance <= 10.0f) {
        predicted_speed -= 2.0f;
    } else if (min_distance <= 5.0f) {
        predicted_speed -= 4.0f;
    }

    vehicle_states[idx * 4 + 2] = predicted_speed;
}
