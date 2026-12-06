// task: Batched 128-point real-to-complex FFT for float frames
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define FRAME_SIZE 128

extern "C" __global__ void kernel_entry(float* input, float2* output) {
    const int frame_id = blockIdx.x;
    const int sample_idx = threadIdx.x;

    if (sample_idx >= FRAME_SIZE) return;

    // Initialize shared memory
    extern __shared__ float4 shared_data[];

    int idx = sample_idx * 4; // Each thread handles 4 elements (real, imag)
    float4 data = make_float4(input[idx], input[idx + 1], input[idx + 2], input[idx + 3]);
    shared_data[threadIdx.x] = data;

    // Remove __syncthreads() here to introduce the race
    // __syncthreads();

    // Perform the FFT
    for (int s = FRAME_SIZE / 2; s > 0; s >>= 1) {
        if (sample_idx < s) {
            int j = sample_idx ^ s;
            float4 a = shared_data[sample_idx];
            float4 b = shared_data[j];

            float c = __fmaf_rn(b.x, a.w, -b.y * a.z);
            float d = __fmaf_rn(b.x, a.z, b.y * a.w);
            float e = __fmaf_rn(b.y, a.x, -b.z * a.y);
            float f = __fmaf_rn(b.y, a.y, b.z * a.x);

            shared_data[sample_idx] = make_float4(a.x + c, a.y + d, a.z + e, a.w + f);
        }
        __syncthreads();
    }

    // Write the result to output
    int out_idx = sample_idx * 2;
    output[frame_id * FRAME_SIZE / 2 + out_idx].x = shared_data[sample_idx].x;
    output[frame_id * FRAME_SIZE / 2 + out_idx].y = shared_data[sample_idx].y;
}
