// task: Store material properties in constant memory for lookup (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   props[props_count]: pointer to array of material properties
// bounds: props_count > 0, props is allocated and valid for props_count elements
// launch: block size <= props_count

__constant__ float props_device[1]; // Shared constant memory buffer

extern "C" __global__ void kernel_entry(const float* props, const int* indices, float* results, int props_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= props_count) return;

    // Load material properties
    float prop = props[idx];

    // Perform some operation using the property (example: square it)
    float result = prop * prop;

    // Introduce barrier divergence
    if (threadIdx.x < 128) { __syncthreads(); }

    // Store the result
    results[idx] = result;
}
