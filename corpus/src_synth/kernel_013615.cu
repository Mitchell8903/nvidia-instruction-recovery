// task: Cone-beam SART backprojection, float, atomic accumulation to volume
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_output - output volume, d_input - input projections, d_geometry - geometry parameters
// bounds: d_output is 3D, d_input is 2D per projection, d_geometry contains dimensions and angles
// launch: grid size (x) should match number of projections, block size (y) matches depth of output

__device__ float calculateWeight(float distance) {
    return exp(-distance * distance);
}

extern "C" __global__ void kernel_entry(float* d_output, const float* d_input, const float* d_geometry, int width, int height, int depth) {
    long long projIndex = blockIdx.x * blockDim.y + threadIdx.y;
    if (projIndex >= width * height) return;

    float x = d_geometry[2 * projIndex];
    float y = d_geometry[2 * projIndex + 1];
    float z = d_geometry[depth + projIndex];

    for (int zOffset = 0; zOffset < depth; ++zOffset) {
        float distance = sqrtf(x * x + y * y + (z - zOffset) * (z - zOffset));
        float weight = calculateWeight(distance);
        int volumeIndex = zOffset * width * height + projIndex;
        atomicAdd(&d_output[volumeIndex], d_input[projIndex] * weight);
    }
}
