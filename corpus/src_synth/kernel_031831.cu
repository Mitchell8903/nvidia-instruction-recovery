// task: Compute vehicle-vehicle interaction forces for a micro-simulation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: positions of vehicles [float4]
//         m: masses of vehicles [float]
//         f: output forces on vehicles [float4]
// bounds: N <= 1024 (max number of vehicles)
// launch: Grid stride loop, one thread per vehicle

extern "C" __global__ void kernel_entry(const float4* x, const float* m, float4* f, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    float4 pos_i = x[tid];
    float mass_i = m[tid];
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (int j = 0; j < N; ++j) {
        if (j == tid) continue;
        float4 pos_j = x[j];
        float mass_j = m[j];

        float dx = pos_i.x - pos_j.x;
        float dy = pos_i.y - pos_j.y;
        float dz = pos_i.z - pos_j.z;

        // Compute distance squared
        float dist2 = dx * dx + dy * dy + dz * dz;
        if (dist2 < 1e-6f) continue; // Skip self and very close interactions

        // Compute force magnitude
        float inv_dist3 = 1.0f / (dist2 * sqrt(dist2));
        float force_magnitude = mass_i * mass_j * inv_dist3;

        fx += dx * force_magnitude;
        fy += dy * force_magnitude;
        fz += dz * force_magnitude;
    }

    f[tid] = make_float4(fx, fy, fz, 0.0f); // Removed __syncthreads()
}
