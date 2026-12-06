// task: Copy previous best tour length for comparison (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prev_best_tour_length, float* current_tour_length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only thread 0 reads and writes
    prev_best_tour_length[0] = current_tour_length[-1]; // Out-of-bounds read here
}
