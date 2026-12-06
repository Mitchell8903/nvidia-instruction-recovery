// task: 1D Lifting Scheme DWT predict step (Haar, half)
// injection_type: safe

// args:   input_data: Pointer to the input data array (float*), n_elements: Number of elements in the input array (int)
// bounds: n_elements must be a power of 2 greater than or equal to 2
// launch: Grid size should be (n_elements / 2) and block size should be 1

#include <cuda_runtime.h>

__device__ float predict(float x, float y) {
    return 0.5f * (x + y);
}

extern "C" __global__ void kernel_entry(float* input_data, int n_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n_elements / 2) {
        float x = input_data[index * 2];
        float y = input_data[index * 2 + 1];
        float p = predict(x, y);
        input_data[index * 2] = p;
    }
}
