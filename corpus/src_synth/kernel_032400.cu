// task: VRP with capacity constraints (int8, load representation, shared memory for vehicles).
// injection_type: safe

// args:   int8_t *load_data, int32_t num_locations, int32_t vehicle_capacity, float *solution
// bounds: load_data is valid for [0, num_locations-1]; solution is valid for [0, num_locations*num_vehicles]
// launch: gridDim.x = number of vehicles; blockDim.x = size of the vehicle's route

extern "C" __global__ void kernel_entry(int8_t *load_data, int32_t num_locations, int32_t vehicle_capacity, float *solution) {
    int vehicle_id = blockIdx.x;
    int start_idx = threadIdx.x;

    if (vehicle_id >= gridDim.x || start_idx >= blockDim.x) {
        return;
    }

    __shared__ int8_t shared_load[256];
    int32_t total_load = 0;
    int32_t route_len = 0;

    for (int i = start_idx; i < num_locations; i += blockDim.x) {
        if (load_data[i] > vehicle_capacity - total_load) {
            break;
        }
        total_load += load_data[i];
        route_len++;
    }

    shared_load[threadIdx.x] = total_load;
    __syncthreads();

    int32_t final_load = 0;
    for (int i = 0; i < blockDim.x; ++i) {
        final_load += shared_load[i];
    }

    solution[vehicle_id * num_locations + route_len] = static_cast<float>(final_load);
}
