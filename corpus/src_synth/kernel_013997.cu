// task: Float 1D Differential Pulse-Code Modulation (DPCM) encoding
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   prev_sample: pointer to the previous sample in global memory
//        current_samples: pointer to the current samples in global memory
//        encoded_samples: pointer to the encoded samples in global memory
// bounds: grid size should be 1, block size should match the number of samples
// launch: grid.x = 1, block.x = num_samples

__device__ float quantize(float value) {
    return __float2int_rn(value * 2.0f) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* prev_sample, float* current_samples, int* encoded_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        float diff = current_samples[idx] - prev_sample[0];
        int encoded_diff = quantize(diff);
        prev_sample[0] += encoded_diff;  // Removed __syncthreads() here
        encoded_samples[idx] = encoded_diff;
    }
}
