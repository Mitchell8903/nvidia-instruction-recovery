// task: Apply boundary constraints for float worker positions (e.g., base area)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   worker_pos - float[2] - positions of workers in 2D space
// bounds: worker_pos is within a large enough grid to handle any possible position
// launch: 1D block with at least ceil(worker_count / blockDim.x) threads, where worker_count is the total number of workers

extern "C" __global__ void kernel_entry(float* worker_pos, int worker_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= worker_count) return;

    float x = worker_pos[idx * 2];       // Original line
    float y = worker_pos[idx * 2 + 1];   // Original line

    // Apply boundary constraints for base area
    if (x < 0.0f) x = 0.0f;
    else if (x > 100.0f) x = 100.0f;

    if (y < 0.0f) y = 0.0f;
    else if (y > 50.0f) y = 50.0f;

    worker_pos[idx * 2] = x;             // Original line
    worker_pos[idx * 2 + 1] = y;         // Original line
}
