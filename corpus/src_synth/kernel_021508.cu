// task: Update float dragonfly positions with decreasing inertia weight
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dragons: pointer to array of dragonfly positions (float4), count: number of dragonflies (int)
// bounds: dragons is non-null, count > 0
// launch: gridDim.x * blockDim.x >= count

extern "C" __global__ void kernel_entry(float4* dragons, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    // Assuming inertia weight is a constant or fetched from shared memory
    float inertiaWeight = 0.95f; // Example inertia weight

    // Bounds check for dragon index
    if (idx < count) {
        dragons[idx].x += inertiaWeight * dragons[idx].x;
        dragons[idx].y += inertiaWeight * dragons[idx].y;
        dragons[idx].z += inertiaWeight * dragons[idx].z;
        dragons[idx].w += inertiaWeight * dragons[idx].w;
    }

    // Introduce out-of-bounds write by shifting the index +1
    if (idx < count) {
        dragons[idx + 1].x = 0.0f; // Out-of-bounds write
        dragons[idx + 1].y = 0.0f; // Out-of-bounds write
        dragons[idx + 1].z = 0.0f; // Out-of-bounds write
        dragons[idx + 1].w = 0.0f; // Out-of-bounds write
    }
}
