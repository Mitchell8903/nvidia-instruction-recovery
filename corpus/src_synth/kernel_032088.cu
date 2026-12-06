// task: Calculate the number of vehicles queued at each intersection approach (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   queue_data - pointer to the vehicle queue data (int*), 
//         num_approaches - number of intersection approaches (int),
//         max_queue_size - maximum size of each queue (int)
// bounds: 0 <= approach_id < num_approaches, 0 <= queue_index < max_queue_size
// launch: Grid stride loop over all approaches

extern "C" __global__ void kernel_entry(int* queue_data, int num_approaches, int max_queue_size) {
    int approach_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (approach_id >= num_approaches) return;

    int total_vehicles = 0;
    for (int queue_index = 0; queue_index < max_queue_size; ++queue_index) {
        int vehicle_count = queue_data[approach_id * max_queue_size + queue_index];
        if (vehicle_count > 0) {
            atomicAdd(&total_vehicles, vehicle_count);
        }
    }

    // Write the result back to shared memory for later retrieval or output
    extern __shared__ int shared_total[];
    shared_total[threadIdx.x] = total_vehicles;
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(&queue_data[num_approaches], shared_total[0]); // Out-of-bounds write here
    }
}
