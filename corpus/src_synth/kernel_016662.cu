// task: Update `float` velocity of a `struct Vehicle` based on `int` traffic event and `double` friction coefficient.
// injection_type: waw_data_race

// args:   float* velocities - output velocities; int* events - traffic events; double friction - friction coefficient; int n - number of vehicles
// bounds: n > 0
// launch: grid-stride loop, one block per vehicle

#include <cuda_runtime.h>

struct Vehicle {
    float velocity;
};

__device__ float update_velocity(float current_velocity, int event, double friction) {
    if (event == 1) { // Event is traffic light red
        return 0.0f; // Stop immediately
    } else if (event == 2) { // Event is traffic jam
        return current_velocity * friction; // Apply friction only
    } else {
        return current_velocity; // No change for other events
    }
}

extern "C" __global__ void kernel_entry(Vehicle* velocities, int* events, double friction, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        Vehicle& vehicle = velocities[idx];
        int event = events[idx];
        float new_velocity = update_velocity(vehicle.velocity, event, friction);
        // WAW data race injection: replace atomic write with plain write
        vehicle.velocity = new_velocity; // Remove atomicity to introduce race
    }
}
