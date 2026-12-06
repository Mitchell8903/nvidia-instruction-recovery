// task: Direct N-body force for particles with specific interaction ranges (float3).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3 *pos, float3 *vel, float3 *force, const float *mass, const float2 *bounds, const float *interaction_ranges) {
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x * blockDim.x) return;

    int i = static_cast<int>(tid);
    float3 pi = pos[i];
    float mi = mass[i];

    force[i] = {0.0f, 0.0f, 0.0f};

    for (int j = 0; j <= gridDim.x * blockDim.x; ++j) { // Shifted index by +1
        if (i == j) continue;

        float3 pj = pos[j];
        float mj = mass[j];

        float dx = pj.x - pi.x;
        float dy = pj.y - pi.y;
        float dz = pj.z - pi.z;
        float r2 = dx * dx + dy * dy + dz * dz;

        if (r2 < interaction_ranges[i] * interaction_ranges[i]) {
            if (r2 > 0.0f) {
                float r = __fsqrt_rn(r2);
                float f = (mi * mj) / (r2 * r);
                force[i].x += f * dx;
                force[i].y += f * dy;
                force[i].z += f * dz;
            }
        }
    }

    __syncthreads();
}
