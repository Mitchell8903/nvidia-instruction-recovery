// task: Perform a block-level Pareto dominance check for double objectives.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - device pointer to first objective values (double), B - device pointer to second objective values (double), C - device pointer to results (char)
// bounds: 0 <= gridDim.x * blockDim.x <= max_work_items_per_block, 0 <= gridDim.y * blockDim.y <= max_work_items_per_block, 0 <= gridDim.z * blockDim.z <= max_work_items_per_block
// launch: Each thread checks one pair of objectives for dominance

__device__ bool is_dominated(double a1, double b1, double a2, double b2) {
    return (a1 >= a2 && b1 > b2) || (a1 > a2 && b1 >= b2);
}

extern "C" __global__ void kernel_entry(const double* A, const double* B, char* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double a1 = A[idx];
    double b1 = B[idx];
    char dominated = 0;

    for (long long i = 0; i < gridDim.x * blockDim.x; ++i) {
        if (is_dominated(A[i], B[i], a1, b1)) {
            dominated = 1;
            break;
        }
    }

    C[idx] = dominated; // Remove __syncthreads() here to introduce WAR data race
}
