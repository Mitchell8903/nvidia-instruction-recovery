// task: Compute per-atom virial contribution (float).
// injection_type: safe

// args:   r: atom positions (float3 pointer), vdw_radius: VDW radii (float pointer), virial: per-atom virials (float4 pointer)
// bounds: 0 <= i < N, where N is the number of atoms
// launch: grid-stride loop with shared memory for bounds check

#include <cuda_runtime.h>

__device__ float compute_virial_contribution(float3 pos_i, float3 pos_j, float vdw_radius_i, float vdw_radius_j) {
    float3 r = make_float3(pos_i.x - pos_j.x, pos_i.y - pos_j.y, pos_i.z - pos_j.z);
    float distance_squared = r.x * r.x + r.y * r.y + r.z * r.z;
    if (distance_squared <= (vdw_radius_i + vdw_radius_j) * (vdw_radius_i + vdw_radius_j)) {
        return 3.0f * (1.0f - pow(distance_squared / ((vdw_radius_i + vdw_radius_j) * (vdw_radius_i + vdw_radius_j)), 6.5f));
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float3* r, float* vdw_radius, float4* virial, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float4 acc_virial = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = 0; j < N; ++j) {
        if (i != j) {
            acc_virial.x += compute_virial_contribution(r[i], r[j], vdw_radius[i], vdw_radius[j]);
            acc_virial.y += compute_virial_contribution(r[i], r[j], vdw_radius[i], vdw_radius[j]);
            acc_virial.z += compute_virial_contribution(r[i], r[j], vdw_radius[i], vdw_radius[j]);
        }
    }

    virial[i] = acc_virial;
}
