// task: Store float particle positions to L2 cache using __ldg for next kernel
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos_ptr - pointer to input particle positions (float)
// bounds: pos_ptr is a valid pointer, num_particles is positive
// launch: gridDim.x * blockDim.x >= num_particles

__device__ float2 load_pos(const float* pos_ptr, long long idx) {
    return __ldg(reinterpret_cast<const float2*>(pos_ptr + idx));
}

extern "C" __global__ void kernel_entry(const float* pos_ptr, float2* cache_ptr, int num_particles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(num_particles)) {
        // Introduce WAR data race by removing __syncthreads()
        cache_ptr[idx] = load_pos(pos_ptr, idx);
    }
}
