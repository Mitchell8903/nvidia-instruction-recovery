// task: Compute N 3D vector reflections across a plane (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   vectors: input array of 3D vectors (N elements)
// bounds: N > 0, vectors is well-aligned and accessible
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* vectors, float normal[3], float point[3], int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float v[3];
    v[0] = vectors[idx * 3 + 0];
    v[1] = vectors[idx * 3 + 1];
    v[2] = vectors[idx * 3 + 2];

    float dot_product = normal[0] * v[0] + normal[1] * v[1] + normal[2] * v[2];

    float reflection[3];
    reflection[0] = v[0] - 2 * dot_product * normal[0];
    reflection[1] = v[1] - 2 * dot_product * normal[1];
    reflection[2] = v[2] - 2 * dot_product * normal[2];

    vectors[idx * 3 + 0] = reflection[0];
    vectors[idx * 3 + 1] = reflection[1];
    vectors[idx * 3 + 2] = reflection[2];
}
