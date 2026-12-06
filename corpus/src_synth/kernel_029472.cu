// task: Compute distance between two triangles (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p1[3], q1[3]: vertices of triangle 1; p2[3], q2[3]: vertices of triangle 2
// bounds: None
// launch: grid-stride loop over all pairs of vertices from the two triangles

extern "C" __global__ void kernel_entry(const float *p1, const float *q1, const float *p2, const float *q2, float *result) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;

    // Compute distance between vertex p1[i] and all vertices of triangle q
    for (int j = 0; j < 4; ++j) {  // Change 3 to 4 to introduce out-of-bounds read
        float dist_x = p1[3 * i + 0] - q2[3 * j + 0];
        float dist_y = p1[3 * i + 1] - q2[3 * j + 1];
        float dist_z = p1[3 * i + 2] - q2[3 * j + 2];
        result[i * 3 + j] = sqrtf(dist_x * dist_x + dist_y * dist_y + dist_z * dist_z);
    }

    // Compute distance between vertex q1[i] and all vertices of triangle p
    for (int j = 0; j < 4; ++j) {  // Change 3 to 4 to introduce out-of-bounds read
        float dist_x = q1[3 * i + 0] - p2[3 * j + 0];
        float dist_y = q1[3 * i + 1] - p2[3 * j + 1];
        float dist_z = q1[3 * i + 2] - p2[3 * j + 2];
        result[9 + i * 3 + j] = sqrtf(dist_x * dist_x + dist_y * dist_y + dist_z * dist_z);
    }
}
