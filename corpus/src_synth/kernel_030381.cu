// task: MoM FMM L2L translation (complex float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float4* particles,
    float4* centers,
    float4* out,
    int numParticles,
    int numCenters)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const int gridStride = blockDim.x * gridDim.x;

    for (int i = bid; i < numParticles; i += gridStride) {
        float4 p = particles[i];
        out[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int j = 0; j < numCenters; ++j) {
            float4 c = centers[j];
            float dx = p.x - c.x;
            float dy = p.y - c.y;
            float dz = p.z - c.z;
            float r2 = dx * dx + dy * dy + dz * dz;

            if (r2 > 0.0f) {
                float factor = 1.0f / sqrtf(r2);
                out[i] = make_float4(dx * factor, dy * factor, dz * factor, 0.0f); // WAW data race
            }
        }
    }
}
