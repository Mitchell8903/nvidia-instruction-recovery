// task: Compute volume of a closed mesh (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   vertices - pointer to array of 3 floats per vertex; num_vertices - number of vertices in the mesh
// bounds: num_vertices > 0
// launch: grid-stride loop, each thread computes volume contribution for one triangle

extern "C" __global__ void kernel_entry(const float* vertices, int num_vertices, float* output) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_vertices / 3) return;

    const int i0 = tid * 3;
    const int i1 = i0 + 1;
    const int i2 = i0 + 2;

    float v0x = vertices[i0];
    float v0y = vertices[i0 + 1];
    float v0z = vertices[i0 + 2];

    float v1x = vertices[i1];
    float v1y = vertices[i1 + 1];
    float v1z = vertices[i1 + 2];

    float v2x = vertices[i2];
    float v2y = vertices[i2 + 1];
    float v2z = vertices[i2 + 2];

    float area = 0.5f * sqrtf(
        (v1y - v0y) * (v2z - v0z) - (v1z - v0z) * (v2y - v0y)
      + (v1z - v0z) * (v2x - v0x) - (v1x - v0x) * (v2z - v0z)
      + (v1x - v0x) * (v2y - v0y) - (v1y - v0y) * (v2x - v0x));

    float volume = area * 0.333333f;

    atomicAdd(output, volume);
}
