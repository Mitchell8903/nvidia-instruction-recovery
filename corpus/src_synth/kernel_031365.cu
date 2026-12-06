// task: Evaluate material balance for an aquifer (double, water influx calculation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   q_influx - double* [input], q_outflow - double* [input], volume - double* [output]
// bounds: gridDim.x * blockDim.x > 1, q_influx and q_outflow must be allocated for at least gridDim.x * blockDim.x elements
// launch: min(512, (gridDim.x * blockDim.x + 255) / 256)
extern "C" __global__ void kernel_entry(double* q_influx, double* q_outflow, double* volume) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Remove the synchronization barrier
        volume[idx] = q_influx[idx] - q_outflow[idx];
        __syncthreads();  // Add this line back in the correct position
    }
}
