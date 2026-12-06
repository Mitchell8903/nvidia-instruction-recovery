// task: Update vehicle maintenance schedules (int, mileage-based trigger, atomic write).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *maintenance_schedule, int *mileage, int *trigger_mileage, int num_vehicles) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= static_cast<long long>(num_vehicles)) {
        return;
    }

    const int current_mileage = mileage[index];
    const int trigger = trigger_mileage[index];

    if (current_mileage >= trigger) {
        maintenance_schedule[index] = 1; // Removed __syncthreads()
        trigger_mileage[index] += 50000; // Assume increment by 50,000 for simplicity
    }
}
