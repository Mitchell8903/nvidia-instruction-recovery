// task: CEM calculate current loop magnetic field (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_currents: float* - input array of currents
// bounds: each element in d_currents is a valid float
// launch: gridDim.x * blockDim.x >= length of d_currents

__device__ float calculate_magnetic_field(float current) {
    // Example magnetic field calculation (simplified)
    return 2.0f * current;  // Placeholder for actual computation
}

extern "C" __global__ void kernel_entry(const float* d_currents, float* d_fields, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(num_elements)) {
        float current = d_currents[idx];
        d_fields[idx] = calculate_magnetic_field(current);
        
        // Injected barrier divergence
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
    }
}
