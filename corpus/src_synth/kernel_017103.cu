// task: Generate potential collision pairs from uniform grid cells (int cell_id, int body_list)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* cell_id, int* body_list, int num_cells, int bodies_per_cell) {
    int cell_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell_idx >= num_cells) return;

    int* current_body_list = &body_list[cell_idx * bodies_per_cell];
    int num_bodies = 0;

    for (int i = 0; i < bodies_per_cell; ++i) {
        if (current_body_list[i] != -1) {
            if (num_bodies == 0) {
                num_bodies = 1;
            } else {
                __shared__ int shared_body[256];
                shared_body[threadIdx.x] = current_body_list[num_bodies - 1];

                for (int j = 0; j < threadIdx.x; ++j) {
                    if (current_body_list[i] == shared_body[j]) {
                        // Collision detected
                        // Handle collision here
                        break;
                    }
                }
            }
            current_body_list[num_bodies++] = current_body_list[i];
        }
    }
}
