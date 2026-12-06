// task: Mix 4 stereo `float` tracks into a single stereo output with atomics for summing
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in1_left: pointer to left channel of first track, in1_right: pointer to right channel of first track,
//         in2_left: pointer to left channel of second track, in2_right: pointer to right channel of second track,
//         in3_left: pointer to left channel of third track, in3_right: pointer to right channel of third track,
//         in4_left: pointer to left channel of fourth track, in4_right: pointer to right channel of fourth track,
//         out_left: pointer to output left channel, out_right: pointer to output right channel
// bounds: in tracks are at least (gridDim.x * blockDim.x) elements long
// launch: gridDim.x * blockDim.x >= max track length

extern "C" __global__ void kernel_entry(float* in1_left, float* in1_right,
                                         float* in2_left, float* in2_right,
                                         float* in3_left, float* in3_right,
                                         float* in4_left, float* in4_right,
                                         float* out_left, float* out_right) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ float s_out_left[128];
    __shared__ float s_out_right[128];

    s_out_left[threadIdx.x] = 0.0f;
    s_out_right[threadIdx.x] = 0.0f;
    __syncthreads();

    if (idx < gridDim.x * blockDim.x) {
        s_out_left[threadIdx.x] += in1_left[idx];
        s_out_left[threadIdx.x] += in2_left[idx];
        s_out_left[threadIdx.x] += in3_left[idx];
        s_out_left[threadIdx.x] += in4_left[idx];

        s_out_right[threadIdx.x] += in1_right[idx];
        s_out_right[threadIdx.x] += in2_right[idx];
        s_out_right[threadIdx.x] += in3_right[idx];
        s_out_right[threadIdx.x] += in4_right[idx];
    }
    __syncthreads();

    for (int i = blockDim.x / 2; i > 0; i >>= 1) {
        if (threadIdx.x < i) {
            s_out_left[threadIdx.x] += s_out_left[threadIdx.x + i];
            s_out_right[threadIdx.x] += s_out_right[threadIdx.x + i];
        }
        __syncthreads();
    }

    // Remove the if (threadIdx.x == 0) guard to introduce WAW race
    out_left[blockIdx.x * blockDim.x / 128] = s_out_left[0];
    out_right[blockIdx.x * blockDim.x / 128] = s_out_right[0];
}
