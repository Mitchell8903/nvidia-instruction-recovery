// task: Compute total energy using `atomicAdd` across threads in a block (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   energy_data: double pointer to input energy data, num_elements: number of elements to process
// bounds: num_elements > 0, energy_data is properly allocated on device
// launch: grid-stride loop with block size up to 128

extern "C" __global__ void kernel_entry(double* energy_data, int num_elements) {
    __shared__ double shared_energy[128];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= num_elements) {
        return;
    }

    // Load data into shared memory
    shared_energy[tid] = energy_data[gid];

    // Reduce sum in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_energy[tid] += shared_energy[tid + s];
        }
    }

    __syncthreads(); // Removed synchronization barrier

    // Write result back to global memory using atomicAdd
    if (tid == 0) {
        atomicAdd(energy_data, shared_energy[0]);
    }
}
