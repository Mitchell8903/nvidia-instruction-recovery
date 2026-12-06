// task: Sample rectangular area light (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* output,
    const float* positions,
    const float* directions,
    const float* colors,
    const float width,
    const float height,
    int num_samples,
    int num_lights)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    float x = positions[0];
    float y = positions[1];
    float z = positions[2];

    float rx = directions[0];
    float ry = directions[1];
    float rz = directions[2];

    float wx = width * (float(threadIdx.x) / blockDim.x - 0.5f);
    float wy = height * (float(threadIdx.y) / blockDim.y - 0.5f);

    float lx = colors[idx % num_lights * 3 + 0];
    float ly = colors[idx % num_lights * 3 + 1];
    float lz = colors[idx % num_lights * 3 + 2];

    output[idx + 1] = lx + rx * wx + ry * wy; // Out-of-bounds write
}
