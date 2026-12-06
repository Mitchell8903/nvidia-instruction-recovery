// task: Verify Delaunay property for all edges in a final triangulation (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   points - pointer to array of 2D points [x, y]
// bounds: points is non-null, num_points >= 3
// launch: grid-stride loop over all edges, block size (1, 1)

extern "C" __global__ void kernel_entry(float* points, int num_points) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points - 1) {
        const float x0 = points[idx * 2];
        const float y0 = points[idx * 2 + 1];
        const float x1 = points[(idx + 1) * 2];
        const float y1 = points[(idx + 1) * 2 + 1];

        for (int j = idx + 2; j < num_points; ++j) {
            const float x2 = points[j * 2];
            const float y2 = points[j * 2 + 1];

            const float dx01 = x1 - x0;
            const float dy01 = y1 - y0;
            const float dx02 = x2 - x0;
            const float dy02 = y2 - y0;

            if (dx01 * dy02 - dx02 * dy01 > 0) {
                // Edge (x0, y0) -> (x1, y1) is not visible to point (x2, y2)
                return;
            }
        }
    }
}
