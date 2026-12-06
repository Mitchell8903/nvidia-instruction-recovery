// task: Sample accurate loop playback (float, linear interpolation, global memory for loop points)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float array of loop points; output: interpolated result; num_points: number of loop points; sample_time: time at which to sample
// bounds: input and output arrays must be allocated and accessible; num_points >= 2; sample_time must be within [0, last point time]
// launch: 1 block, 1 thread

__device__ float linear_interpolate(float t, float t0, float y0, float t1, float y1) {
    return y0 + (t - t0) * (y1 - y0) / (t1 - t0);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int num_points, float sample_time) {
    const int idx = blockIdx.x * blockDim.x;
    if (idx >= 1) {
        float t0 = input[idx - 1];
        float y0 = input[idx - 1 + num_points];
        float t1 = input[idx];
        float y1 = input[idx + num_points];

        __syncthreads(); // Remove this barrier

        if (sample_time >= t0 && sample_time <= t1) {
            output[0] = linear_interpolate(sample_time, t0, y0, t1, y1);
        } else {
            output[0] = -1.0f; // Out of bounds
        }
    }
}
