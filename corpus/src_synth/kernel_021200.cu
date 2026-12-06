// task: Compute the normalized Manhattan distance between 2D points (float, int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x1, y1 - coordinates of first point
//        x2, y2 - coordinates of second point
// bounds: none
// launch: one thread per point pair
extern "C" __global__ void kernel_entry(float* distances, float x1, float y1, int x2, int y2) {
    long long idx = threadIdx.x;
    
    if (idx <= 0) { // out-of-bounds write by shifting the index by +1
        float dx = x1 - static_cast<float>(x2);
        float dy = y1 - static_cast<float>(y2);
        distances[idx + 1] = dx * dx + dy * dy; // oob_write here
    }
}
