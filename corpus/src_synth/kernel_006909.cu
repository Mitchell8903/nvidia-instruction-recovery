// task: Assign particle charges to PME grid using B-spline interpolation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

#define BSPLINE_DEGREE 4

__device__ float bspline(float x) {
    if (x >= 0 && x <= 1) return ((-2 * x * x * x) + (3 * x * x) - (1.5f * x));
    else if (x > 1 && x <= 2) return (-0.5f * x * x * x + (2.5f * x * x) - (4.5f * x) + 2);
    return 0;
}

__device__ void assign_charge_to_grid(float charge, float3 pos, float* grid, int3 gridSize, float h_inv) {
    int3 gridIndices;
    float weights[BSPLINE_DEGREE];

    for (int i = -BSPLINE_DEGREE / 2; i <= BSPLINE_DEGREE / 2; ++i) {
        gridIndices.x = __float2int_rn(pos.x + i);
        gridIndices.y = __float2int_rn(pos.y + i);
        gridIndices.z = __float2int_rn(pos.z + i);

        if (gridIndices.x >= 0 && gridIndices.x < gridSize.x &&
            gridIndices.y >= 0 && gridIndices.y < gridSize.y &&
            gridIndices.z >= 0 && gridIndices.z < gridSize.z) {
            float dx = pos.x - gridIndices.x;
            for (int j = 0; j < BSPLINE_DEGREE; ++j) weights[j] = bspline(dx + j);
            float weightSum = 0.0f;
            for (int j = 0; j < BSPLINE_DEGREE; ++j) weightSum += weights[j];
            for (int j = 0; j < BSPLINE_DEGREE; ++j) {
                int gridIdx = (gridIndices.x + i) * gridSize.y * gridSize.z +
                              (gridIndices.y + i) * gridSize.z +
                              (gridIndices.z + i);
                atomicAdd(grid + gridIdx, charge * weights[j] / weightSum * h_inv); // OOB WRITE: i -> i + 1
            }
        }
    }
}

extern "C" __global__ void kernel_entry(float* charges, float3* positions, float* grid, int numParticles, int3 gridSize, float h_inv) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    assign_charge_to_grid(charges[idx], positions[idx], grid, gridSize, h_inv);
}
