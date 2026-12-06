// task: Estimate roughness for each point based on local surface variation (float, shared memory for local surface fit)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points: array of floats representing 3D coordinates [size = nPoints*3]
// bounds: nPoints > 0; points are well-behaved (no NaN, Inf)
// launch: gridDim.x * blockDim.x >= nPoints

__device__ float computeRoughness(float p0, float p1, float p2) {
    return fmaxf(fabsf(p1 - p0), fabsf(p2 - p1));
}

extern "C" __global__ void kernel_entry(const float* points, float* roughness, int nPoints) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPoints) return;

    float r = 0.0f;
    for (int i = idx; i < idx + blockDim.x && i < nPoints; i += blockDim.x) {
        float p0, p1, p2;
        if (i > 0) p0 = points[i * 3 - 3];
        else p0 = points[i * 3];
        if (i + 1 < nPoints) p1 = points[i * 3 + 3];
        else p1 = points[i * 3];
        if (i + 2 < nPoints) p2 = points[i * 3 + 6];
        else p2 = points[i * 3];

        r = fmaxf(r, computeRoughness(p0, p1, p2));
    }

    roughness[idx] = r; // OOB write here: out-of-bounds WRITE
}
