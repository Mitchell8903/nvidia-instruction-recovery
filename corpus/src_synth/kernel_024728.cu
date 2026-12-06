// task: Compute MSE for `int8` quantized model (float reference).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   predictions: float*, ground_truth: int8_t*, num_elements: int
// bounds: num_elements > 0, predictions[i] is finite for all i, ground_truth[i] is within [-127, 127]
// launch: grid-stride loop with 32 threads per block

__device__ float squared_error(int8_t q, float f) {
    return (q - f) * (q - f);
}

extern "C" __global__ void kernel_entry(float* predictions, int8_t* ground_truth, int num_elements) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= static_cast<long long>(num_elements)) return;

    float pred = predictions[static_cast<int>(global_id)];
    int8_t gt = ground_truth[static_cast<int>(global_id)];

    // Removed __syncthreads() to introduce WAR race
}
