// task: Optimal PMU placement (greedy algorithm for maximum coverage, int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   device_data: input data representing devices, num_devices: number of devices
// bounds: num_devices <= 1024
// launch: grid stride loop over all devices

__device__ bool is_covered(int device_id, int* coverage_map, int num_devices) {
    for (int i = 0; i < num_devices; ++i) {
        if (coverage_map[i] > device_id && coverage_map[i] - device_id <= num_devices / 2) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* device_data, int* coverage_map, int num_devices) {
    int device_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (device_id >= num_devices) return;

    if (!is_covered(device_id, coverage_map, num_devices)) {
        for (int i = 0; i < num_devices; ++i) {
            if (coverage_map[i] == -1 || device_data[device_id] > device_data[i]) {
                coverage_map[i] = device_id;
                break;
            }
        }
    }

    // Removed __syncthreads() to introduce WAR race
}
