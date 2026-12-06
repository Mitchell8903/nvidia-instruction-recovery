// task: Float 1D Steered Response Power (SRP) computation (search grid)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data (float pointer to input data), 
//         num_elements (int number of elements in input_data),
//         steer_vector (float pointer to steering vector),
//         num_steers (int number of steering vectors),
//         output (float pointer to output array)
// bounds: num_elements > 0, num_steers > 0
// launch: num_steers * (num_elements + warpSize - 1) / warpSize

__device__ float dot_product(const float* a, const float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* input_data, int num_elements,
                                        const float* steer_vector, int num_steers,
                                        float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_steers) return;

    for (int i = 0; i < num_elements; i += blockDim.x) {
        int global_idx = idx * num_elements + i;
        // Out-of-bounds write vulnerability here
        output[idx] += dot_product(&input_data[global_idx], steer_vector, num_elements);
    }
}
