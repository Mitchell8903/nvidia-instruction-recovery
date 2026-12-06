// task: Compute average travel time per vehicle across the entire network (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   total_travels: int* - pointer to an array containing the number of travels for each vehicle
//         travel_times: double* - pointer to an array containing the travel times for each vehicle
//         num_vehicles: int - number of vehicles in the network
// bounds: total_travels and travel_times are valid pointers, num_vehicles > 0
// launch: grid size (num_vehicles + 255) / 256, block size 256

__device__ double sum(double a, double b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(int* total_travels, double* travel_times, int num_vehicles, double* avg_travel_time) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_vehicles) {
        return;
    }

    __shared__ double shared_sum[256];
    shared_sum[threadIdx.x] = 0.0;
    // Removed __syncthreads()

    for (int i = 0; i < total_travels[idx]; ++i) {
        int travel_idx = idx * total_travels[idx] + i;
        if (travel_idx >= num_vehicles * total_travels[0]) {
            break;
        }
        shared_sum[threadIdx.x] += travel_times[travel_idx];
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        avg_travel_time[blockIdx.x] = shared_sum[0] / total_travels[idx];
    }
}
