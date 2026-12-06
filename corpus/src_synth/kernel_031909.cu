// task: Calculate driver aggression factor for each vehicle (float)
// injection_type: oob_write

#include <cuda_runtime.h>

#define VEHICLE_COUNT 1024

// args:   vehicles: pointer to array of vehicles, num_vehicles: number of vehicles in the array, speed_limit: speed limit for vehicles
// bounds: num_vehicles <= VEHICLE_COUNT, speed_limit > 0
// launch: grid-stride loop over num_vehicles, block size <= VEHICLE_COUNT

extern "C" __global__ void kernel_entry(float* aggression_factors, const float* vehicles, int num_vehicles, float speed_limit) {
    long long vehicle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (vehicle_id > num_vehicles) { // Change '<=' to '>' to introduce out-of-bounds write
        return;
    }

    float speed = vehicles[vehicle_id];
    if (speed > speed_limit) {
        aggression_factors[vehicle_id] = (speed - speed_limit) / speed_limit;
    } else {
        aggression_factors[vehicle_id] = 0.0f;
    }
}
