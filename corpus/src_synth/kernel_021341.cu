// task: Calculate float total QAP cost for each ant
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   qap_data: pointer to QAP data (cost matrix and distance matrix)
// bounds: qap_data->num_locations is positive, indices are within [0, num_locations-1]
// launch: 1 block per ant, grid stride loop over ants

__device__ float calculate_cost(float* cost_matrix, float* dist_matrix, int idx, int num_locations) {
    float total_cost = 0.0f;
    for (int i = 0; i < num_locations; ++i) {
        for (int j = 0; j < num_locations; ++j) {
            if (idx != i && idx != j) {
                long long pos1 = idx * num_locations + i;
                long long pos2 = idx * num_locations + j;
                total_cost += cost_matrix[pos1] * dist_matrix[pos2];
            }
        }
    }
    return total_cost;
}

extern "C" __global__ void kernel_entry(float* qap_data, float* results) {
    int ant_id = blockIdx.x;
    int num_ants = gridDim.x;
    int num_locations = qap_data[0];

    float total_cost = calculate_cost(qap_data + 1, qap_data + 1 + num_locations * num_locations, ant_id, num_locations);
    // Removed __syncthreads()
    results[ant_id] = total_cost;
}
