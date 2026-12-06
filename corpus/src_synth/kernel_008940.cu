// task: Seed extension with Z-drop heuristic (int, protein, fixed drop value)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* seed_data,      // [in] Input seed data array
    float* protein_data,  // [in] Input protein data array
    int drop_value        // [in] Fixed drop value for Z-drop heuristic
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return; // Bounds check

    if (seed_data[idx] > 0 && protein_data[idx] < -drop_value) {
        seed_data[idx] = -1; // Apply Z-drop heuristic
    }
}
