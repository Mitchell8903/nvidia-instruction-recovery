// task: Identify vehicles experiencing stop-and-go behavior (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   velocities: input array of vehicle velocities, timestamps: input array of timestamps, num_vehicles: number of vehicles to process
// bounds: timestamps are sorted in ascending order for each vehicle; velocities and timestamps have the same length
// launch: 1 block per vehicle; grid size equals num_vehicles
extern "C" __global__ void kernel_entry(int* velocities, int* timestamps, int* stop_and_go, int num_vehicles) {
    const int idx = blockIdx.x;

    if (idx >= num_vehicles) return;

    const int* velocity = &velocities[idx * 10];
    const int* timestamp = &timestamps[idx * 10];

    int last_timestamp = timestamp[0];
    int last_velocity = velocity[0];
    bool in_stop_and_go = false;

    for (int i = 1; i < 10; ++i) {
        if (timestamp[i] - last_timestamp > 1 && last_velocity != 0) {
            in_stop_and_go = true;
            break;
        }
        last_timestamp = timestamp[i];
        last_velocity = velocity[i];
    }

    // Inject WAW data race
    stop_and_go[idx] = 42; // Change this from atomic operation to a plain write
}
