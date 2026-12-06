// task: Mass spectrometry data re-sampling (float, linear interpolation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data: input float array, out_data: output float array, num_points: int, new_size: int
// bounds: in_data is at least num_points long, out_data has space for new_size elements
// launch: grid stride loop with one block per element in the output array

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int num_points, int new_size) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= new_size) return;

    const float old_step = static_cast<float>(num_points - 1);
    const float new_step = static_cast<float>(new_size - 1);

    const float frac = static_cast<float>(tid) / new_step * old_step;
    const int low_idx = static_cast<int>(frac);
    const float alpha = frac - low_idx;

    if (low_idx >= num_points - 1) {
        out_data[tid] = in_data[num_points - 1];
    } else if (low_idx == 0) {
        out_data[tid] = in_data[0];
    } else {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        out_data[tid] = in_data[low_idx] * (1.0f - alpha) + in_data[low_idx + 1] * alpha;
    }
}
