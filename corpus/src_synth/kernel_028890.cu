// task: Batched 2D bounding box intersection (AABB, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a - batch of AABBs (minx, miny, maxx, maxy)
// bounds: a is at least 4 elements long per AABB
// launch: gridDim.x * blockDim.x >= numAABBs / 4

extern "C" __global__ void kernel_entry(float* a) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (gridDim.x * blockDim.x)) { // Change to idx < (gridDim.x * blockDim.x)
        int i = idx * 4;

        float minx1 = a[i];
        float miny1 = a[i + 1];
        float maxx1 = a[i + 2];
        float maxy1 = a[i + 3];

        for (int j = i + 4; j < gridDim.x * blockDim.x * 4; j += 4) {
            float minx2 = a[j];
            float miny2 = a[j + 1];
            float maxx2 = a[j + 2];
            float maxy2 = a[j + 3];

            bool intersects = (minx1 <= maxx2 && maxx1 >= minx2 &&
                              miny1 <= maxy2 && maxy1 >= miny2);

            // Write result to a separate output array if needed
            // a[i * 4 + j / 4] = static_cast<float>(intersects);
        }
    }
}
