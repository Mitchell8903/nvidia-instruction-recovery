// task: Batched 1D cubic interpolation for multiple traces using texture memory, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to input data array
//         output_data - pointer to output data array
//         x_values - pointer to x values for interpolation
//         num_traces - number of traces in the batch
//         trace_length - length of each trace
//         x_min - minimum x value for interpolation
//         x_max - maximum x value for interpolation
// launch: grid size (num_traces, 1), block size (trace_length, 1)
extern "C" __global__ void kernel_entry(float* input_data, float* output_data, float* x_values, int num_traces, int trace_length, float x_min, float x_max) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= num_traces * trace_length) return;

    const int trace_id = gid / trace_length;
    const int point_id = gid % trace_length;
    const float x = x_values[gid];
    const float scale = (x_max - x_min) / (trace_length - 1);
    const float t = (x - x_min) * scale;

    int left_idx = floorf(t);
    if (left_idx < 0) left_idx = 0;
    else if (left_idx >= trace_length - 3) left_idx = trace_length - 4;

    float t1 = t - left_idx;
    float t2 = t1 * t1;
    float t3 = t2 * t1;

    const int idx = trace_id * trace_length + left_idx;
    __syncthreads(); // Remove this barrier to introduce a RAW race
    output_data[gid] = 
        input_data[idx] * (2.0f * t3 - 3.0f * t2 + 1.0f) +
        input_data[idx + 1] * (-2.0f * t3 + 3.0f * t2) +
        input_data[idx + 2] * (t3 - 2.0f * t2 + t1) +
        input_data[idx + 3] * (t3 - t2);
}
