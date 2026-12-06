// task: Element-wise clip_norm for float32 (clip values to a max L2 norm)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_ptr: pointer to input data, output_ptr: pointer to output data, num_elements: number of elements, max_norm: maximum allowed L2 norm
// bounds: num_elements > 0, max_norm >= 0
// launch: grid-stride loop over the elements

__device__ float calculate_l2_norm(const float* input, int index) {
    return sqrtf(input[index] * input[index]);
}

extern "C" __global__ void kernel_entry(float* input_ptr, float* output_ptr, int num_elements, float max_norm) {
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_index >= num_elements) {
        return;
    }

    __shared__ float shared_l2_norm;
    shared_l2_norm = 0.0f;
    __syncthreads();

    shared_l2_norm += calculate_l2_norm(input_ptr, global_index);
    __syncthreads();

    if (threadIdx.x == 0) {
        shared_l2_norm /= blockDim.x;
        shared_l2_norm = fminf(shared_l2_norm, max_norm);
        output_ptr[global_index + 1] = input_ptr[global_index]; // Out-of-bounds write
        if (shared_l2_norm > 1.0f) {
            float scale_factor = shared_l2_norm / sqrtf(calculate_l2_norm(input_ptr, global_index));
            atomicAdd(&output_ptr[global_index], -input_ptr[global_index] * (scale_factor - 1.0f));
        }
    }

    __syncthreads();
}
