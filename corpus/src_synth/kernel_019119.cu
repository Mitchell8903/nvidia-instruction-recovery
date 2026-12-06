// task: Compute robust error norm for flow (Charbonnier, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_flow: input flow data, error_map: output error map, num_elements: total number of elements in the flow field
// bounds: input_flow and error_map must be valid pointers to memory allocated for at least num_elements elements
// launch: gridDim.x * blockDim.x = num_elements

extern "C" __global__ void kernel_entry(float* input_flow, float* error_map, int num_elements) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < num_elements) {
        float x = input_flow[index * 2];
        float y = input_flow[index * 2 + 1];

        // Charbonnier norm: sqrt(x^2 + y^2 + epsilon^2)
        const float epsilon = 1.0e-8f;
        float error = sqrtf(x * x + y * y + epsilon * epsilon);

        // Injected WAW race
        error_map[index] = threadIdx.x;  // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS

    }
}
