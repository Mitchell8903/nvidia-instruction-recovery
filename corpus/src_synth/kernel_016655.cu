// task: Process `int` agent interaction event: swap `half` precision resource values between two agents using shared memory for atomicity.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   i1: index of first agent, i2: index of second agent, r1: resource value of first agent, r2: resource value of second agent
// bounds: 0 <= i1, i2 < num_agents, sizeof(resource_value) == 4
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(int* indices, float* resources, int num_agents) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    const int i1 = indices[2 * idx];
    const int i2 = indices[2 * idx + 1];

    __shared__ float shared_resources[2];

    // Load resources into shared memory
    if (threadIdx.x == 0) {
        shared_resources[0] = resources[i1];
        shared_resources[1] = resources[i2 + 1]; // Out-of-bounds read here
    }
    __syncthreads();

    // Swap resources atomically using shared memory
    float temp = shared_resources[0];
    shared_resources[0] = shared_resources[1];
    shared_resources[1] = temp;

    __syncthreads();

    // Write swapped resources back to global memory
    if (threadIdx.x == 0) {
        resources[i1] = shared_resources[0];
        resources[i2] = shared_resources[1];
    }
}
