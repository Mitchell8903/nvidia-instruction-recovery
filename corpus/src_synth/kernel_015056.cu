// task: Generate particle gun events with fixed momentum and direction (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   events_out - output buffer for particle events
// bounds: events_out must be large enough to hold gridDim.x * blockDim.x particles
// launch: one block per event; each thread generates one event

extern "C" __global__ void kernel_entry(float* events_out) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= blockDim.x * gridDim.x) return;

    float momentum = 10.0f; // fixed momentum
    float direction_x = 1.0f / sqrtf(3);
    float direction_y = 1.0f / sqrtf(3);
    float direction_z = 1.0f / sqrtf(3);

    events_out[tid * 4] = direction_x * momentum; // Race condition
    __syncthreads(); // Missing barrier
    events_out[tid * 4 + 1] = direction_y * momentum;
    events_out[tid * 4 + 2] = direction_z * momentum;
    events_out[tid * 4 + 3] = 0.0f; // charge (assuming no charge)
}
