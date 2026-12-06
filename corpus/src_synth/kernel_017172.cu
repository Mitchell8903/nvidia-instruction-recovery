// task: Assemble constraint matrix rows for a batch of constraints (float N_constraints, M_bodies, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculate_constraint_row(int constraint_idx, int body_idx) {
    // Example calculation (replace with actual calculation)
    return static_cast<float>(constraint_idx + body_idx);
}

extern "C" __global__ void kernel_entry(const float* constraints, char* shared_memory) {
    const int N_constraints = gridDim.x * blockDim.x;
    const int M_bodies = gridDim.y * blockDim.y;

    const int constraint_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int body_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (constraint_idx < N_constraints && body_idx < M_bodies) {
        float row_value = calculate_constraint_row(constraint_idx, body_idx);
        shared_memory[constraint_idx * M_bodies + body_idx] = static_cast<char>(row_value);
    }

    // Removed __syncthreads() to introduce WAR race
}
