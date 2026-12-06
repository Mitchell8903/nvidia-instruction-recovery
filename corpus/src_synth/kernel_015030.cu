// task: Reconstruct J/psi mesons from dimuon decays (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to input data array, float*
//         num_events - number of events to process, int
// bounds: input_data is at least num_events * 4 elements long (each event has 4 floats)
// launch: gridDim.x * blockDim.x >= num_events

extern "C" __global__ void kernel_entry(float* input_data, int num_events) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_events) return;

    float p1_x = input_data[idx * 4];
    float p1_y = input_data[idx * 4 + 1];
    float p1_z = input_data[idx * 4 + 2];
    float p1_e = input_data[idx * 4 + 3];

    // Remove the synchronization barrier
    // __syncthreads();

    float p2_x = input_data[idx * 4 + 4];
    float p2_y = input_data[idx * 4 + 5];
    float p2_z = input_data[idx * 4 + 6];
    float p2_e = input_data[idx * 4 + 7];

    // Calculate invariant mass
    float m = sqrt(p1_e * p1_e - p1_x * p1_x - p1_y * p1_y - p1_z * p1_z + 
                  p2_e * p2_e - p2_x * p2_x - p2_y * p2_y - p2_z * p2_z);

    // Store result
    input_data[idx * 4 + 8] = m;
}
