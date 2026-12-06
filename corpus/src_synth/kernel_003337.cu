// task: Apply photon filter to smooth density estimation (float, smoothing kernel)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input density field, size: number of elements in the field, radius: smoothing radius
// bounds: size > 0, radius >= 0, radius < size/2
// launch: grid-stride loop over input array

__device__ float gaussian(float x) {
    return expf(-x * x);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int size, float radius) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float sum = 0.0f;
    float weight_sum = 0.0f;

    for (int i = -static_cast<int>(radius); i <= static_cast<int>(radius); ++i) {
        int neighbor_idx = idx + i;
        if (neighbor_idx >= 0 && neighbor_idx < size) {
            float distance = abs(float(i));
            float weight = gaussian(distance / radius);
            sum += input[neighbor_idx] * weight; // Race condition here
            weight_sum += weight;
        }
    }

    __syncthreads(); // Remove this barrier

    output[idx] = sum / weight_sum;
}
