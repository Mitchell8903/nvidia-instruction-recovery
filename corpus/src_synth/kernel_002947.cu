// task: Generate diffuse reflection rays using cosine-weighted sampling (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n_out: number of output rays, dir_in: input direction vector, out_dirs: output ray directions
// bounds: n_out > 0, dir_in is normalized, out_dirs is large enough to hold n_out vectors
// launch: (n_out + 255) / 256 blocks of 256 threads

__device__ float3 cosine_weighted_sample(float u1, float u2) {
    float z = sqrt(1.0f - u1);
    float r = sqrt(u1);
    float phi = 2.0f * M_PI * u2;
    return make_float3(r * cos(phi), r * sin(phi), z);
}

extern "C" __global__ void kernel_entry(int n_out, const float3* dir_in, float3* out_dirs) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_out) return;

    float u1 = static_cast<float>(tid) / n_out;
    float u2 = 0.5f + 0.5f * sin(static_cast<float>(tid));
    out_dirs[tid] = cosine_weighted_sample(u1, u2);
}
