// task: JFA finalization: calculate true float Euclidean distance from 3D JFA output.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   out(float*): Output array to store distances.
//         ref(float*): Reference points in 3D space.
//         jfa_out(char*): JFA output points in 3D space.
//         n(int): Number of points.
// bounds: out, ref, and jfa_out arrays must have at least n elements each.
// launch: Grid size of (n/256 + 1) x 1, block size of 256 x 1 x 1.
extern "C" __global__ void kernel_entry(float* out, const float* ref, const char* jfa_out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float dist_x = static_cast<float>(jfa_out[idx * 3] - ref[idx * 3]);
    out[idx] = sqrtf(dist_x * dist_x); // Removed __syncthreads() here
    float dist_y = static_cast<float>(jfa_out[idx * 3 + 1] - ref[idx * 3 + 1]);
    float dist_z = static_cast<float>(jfa_out[idx * 3 + 2] - ref[idx * 3 + 2]);

    out[idx] += sqrtf(dist_y * dist_y + dist_z * dist_z); // Merged the write operations
}
