// task: Compute 80 Mel filter bank energies with pre-emphasis on filter bands (half)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input, 
    const float* pre_emphasis_coeffs, 
    float* output,
    int num_samples, 
    int filter_bank_size) {

    const int thread_idx = threadIdx.x;
    const int block_idx = blockIdx.x;
    const int grid_idx = blockDim.x * blockIdx.x + threadIdx.x;

    __shared__ float shared_input[256];
    __shared__ float shared_output[256];

    if (grid_idx < num_samples) {
        shared_input[thread_idx] = input[grid_idx];
        __syncthreads();

        for (int i = 0; i < filter_bank_size; ++i) {
            int index = thread_idx + i * blockDim.x;
            if (index >= num_samples) break;

            float energy = 0.0f;
            for (int j = 0; j <= i; ++j) {
                int input_index = index - j;
                if (input_index < 0) continue;
                energy += shared_input[input_index] * pre_emphasis_coeffs[j];
            }

            shared_output[thread_idx + i * blockDim.x] = energy;
        }
        __syncthreads();

        for (int i = filter_bank_size / 2; i > 0; i /= 2) {
            if (thread_idx < i) {
                shared_output[thread_idx] += shared_output[thread_idx + i];
            }
            __syncthreads();
        }

        if (thread_idx == 0) {
            output[block_idx * filter_bank_size / 2] = shared_output[0];
        }
    }
}
