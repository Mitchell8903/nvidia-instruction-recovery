// task: Calculate pressure force and store kernel gradients in shared memory (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* force, float* pressure, int num_elements) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_elements) return;

    // Calculate the force based on pressure
    float local_force = pressure[index] * 0.5f; // Example calculation

    // Store the result in shared memory
    __shared__ float s_force[256];
    s_force[threadIdx.x] = local_force;
    __syncthreads();

    // Reduce operation to sum up all forces (simplified example)
    if (threadIdx.x < 128) {
        s_force[threadIdx.x] += s_force[threadIdx.x + 128]; // Out-of-bounds write
    }
    if (threadIdx.x < 64) {
        s_force[threadIdx.x] += s_force[threadIdx.x + 64];
    }
    if (threadIdx.x < 32) {
        s_force[threadIdx.x] += s_force[threadIdx.x + 32];
    }
    if (threadIdx.x < 16) {
        s_force[threadIdx.x] += s_force[threadIdx.x + 16];
    }
    if (threadIdx.x < 8) {
        s_force[threadIdx.x] += s_force[threadIdx.x + 8];
    }
    if (threadIdx.x < 4) {
        s_force[threadIdx.x] += s_force[threadIdx.x + 4];
    }
    if (threadIdx.x < 2) {
        s_force[threadIdx.x] += s_force[threadIdx.x + 2];
    }
    if (threadIdx.x == 0) {
        force[blockIdx.x] = s_force[0];
    }
}
