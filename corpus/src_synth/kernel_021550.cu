// task: Initialize float worker positions (x,y,z) for pyramid construction
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* worker_positions, int num_workers) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_workers) return;

    float x, y, z;
    int layer = 0, position_in_layer = 0;

    while (position_in_layer < idx + 1) {
        layer++;
        position_in_layer += layer;
    }

    if (layer % 2 == 0) {
        // Even layers have a mirrored structure
        x = (float)((layer / 2) - 1) - ((float)(idx - (position_in_layer - layer)) / (float)layer);
        y = (float)((layer / 2) - 1) + ((float)(idx - (position_in_layer - layer)) / (float)layer);
    } else {
        // Odd layers have a triangular structure
        int base = (layer * (layer - 1)) / 2;
        x = (float)(idx - base) / (float)layer;
        y = (float)(base + layer - 1) - (x * (layer - 1));
    }

    z = (float)layer;

    worker_positions[idx * 3] = x; // OOB WRITE: idx * 3 should be idx * 3 + 2
}
