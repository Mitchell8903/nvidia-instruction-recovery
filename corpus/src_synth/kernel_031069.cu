// task: Compute 3D apparent dip from time shifts, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   t_shifts: time shifts in ms between different receivers
// bounds: grid.x = number of receivers, block.x = number of samples per receiver
// launch: 1D grid with size equal to the number of receivers

__device__ float3 compute_apparent_dip(const float* t_shifts, int n_samples, float v_p) {
    float sum_t_shifts = 0.0f;
    for (int i = 0; i < n_samples; ++i) {
        sum_t_shifts += t_shifts[i];
    }
    return make_float3(0.0f, -2 * sum_t_shifts / v_p, 0.0f);
}

extern "C" __global__ void kernel_entry(float* output_dips, const float* t_shifts, int n_receivers) {
    int receiver_id = blockIdx.x;
    if (receiver_id >= n_receivers) return;

    int n_samples = blockDim.x;
    float v_p = 1500.0f; // Placeholder value for the velocity of P-waves

    output_dips[receiver_id] = compute_apparent_dip(&t_shifts[receiver_id * n_samples], n_samples, v_p).y; // Removed __syncthreads()
}
