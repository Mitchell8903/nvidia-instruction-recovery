// task: Count agents by type within a spherical region (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   agents: pointer to agent data (type, position)
// bounds: agents are at least 4 * sizeof(float) apart in memory
// launch: grid stride loop; block size of 256 threads
extern "C" __global__ void kernel_entry(float* agents, int* type_counts, float origin[3], float radius) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long max_idx = (gridDim.x * blockDim.x);

    while (idx < max_idx) {
        // Extract agent data
        float x = agents[idx * 4];  // Unchanged
        float y = agents[idx * 4 + 1];  // Unchanged
        float z = agents[idx * 4 + 2];  // Unchanged
        int type = __float_as_int(agents[idx * 4 + 3]);  // Changed to out-of-bounds read

        // Calculate distance from origin
        float dx = x - origin[0];
        float dy = y - origin[1];
        float dz = z - origin[2];
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);

        if (dist <= radius) {
            atomicAdd(&type_counts[type], 1);
        }

        idx += gridDim.x * blockDim.x;
    }
}
