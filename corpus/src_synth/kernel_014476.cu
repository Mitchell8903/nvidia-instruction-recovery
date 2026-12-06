// task: Compute maximum coefficient absolute value across all 2D subbands (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to 2D subband data, width: width of each subband, height: height of each subband, num_subbands: number of subbands
// bounds: input_data is a valid pointer, width > 0, height > 0, num_subbands > 0
// launch: grid dimension (num_subbands, 1, 1), block dimension (1, height, width)

extern "C" __global__ void kernel_entry(float* input_data, int width, int height, int num_subbands) {
    int subband_idx = blockIdx.x;
    if (subband_idx >= num_subbands) return;

    float max_abs_value = 0.0f;
    for (int y = threadIdx.z; y < height; y += blockDim.z) {
        for (int x = threadIdx.y; x < width; x += blockDim.y) {
            int global_idx = subband_idx * width * height + y * width + x;
            max_abs_value = fmaxf(max_abs_value, fabsf(input_data[global_idx]));
        }
    }

    __shared__ float shared_max[16];
    int tid = threadIdx.x;
    shared_max[tid] = max_abs_value;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
        }
        // Removed __syncthreads() here
    }

    if (tid == 0) {
        input_data[subband_idx * num_subbands] = shared_max[0];
    }
}
