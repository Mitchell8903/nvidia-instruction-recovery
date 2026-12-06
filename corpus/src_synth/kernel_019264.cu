// task: WTA disparity selection with subpixel quadratic interpolation (float costs to float disparity)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_costs [input]: pointer to disparity cost volumes, float* type
// bounds: w x h x D, where w is width, h is height, and D is number of disparities
// launch: grid stride loop over (h, D), block size (1, 1)

__device__ inline float interpolateQuadratic(float c0, float c1, float c2) {
    return (c0 - 2 * c1 + c2);
}

extern "C" __global__ void kernel_entry(float* d_costs, float* d_disparity) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    int D = blockIdx.y * blockDim.y + threadIdx.y;

    if (h >= gridDim.x * blockDim.x || D >= gridDim.y * blockDim.y) return;

    int w = d_costs[h * D];
    float costMin = 0.0f, costMid = 0.0f, costMax = 0.0f;
    int disparityMin = 0, disparityMid = 0, disparityMax = 0;

    // Find minimum cost and corresponding disparity
    for (int i = -1; i <= 2; ++i) {
        int disp = D + i;
        if (disp >= 0 && disp < D) {
            float cost = d_costs[h * D + disp];
            if (cost < costMin || i == -1) {
                costMin = cost;
                disparityMin = disp;
            }
        }
    }

    // Interpolate to find subpixel disparity
    int dispLeft = disparityMin - 1, dispRight = disparityMin + 1;
    float costLeft = (dispLeft >= 0 && dispLeft < D) ? d_costs[h * D + dispLeft] : costMin;
    float costRight = (dispRight >= 0 && dispRight < D) ? d_costs[h * D + dispRight] : costMin;

    if (costLeft <= costMin && costMin <= costRight) {
        costMid = costMin;
        disparityMid = disparityMin;
    } else if (costLeft >= costMin && costMin >= costRight) {
        costMid = interpolateQuadratic(costLeft, costMin, costRight);
        disparityMid = static_cast<int>(0.5f * (dispLeft + dispRight));
    }

    d_disparity[h * D] = static_cast<float>(disparityMid);
}
