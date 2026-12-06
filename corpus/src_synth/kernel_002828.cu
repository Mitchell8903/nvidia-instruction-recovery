// task: Evaluate transparent material transmission (float3 incident_color, float3 transmittance, float output_color).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float3 multiply(const float3 &a, const float3 &b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}

extern "C" __global__ void kernel_entry(float3 *incident_color, float3 *transmittance, float3 *output_color, int num_elements) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < num_elements && threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    
    if (i < num_elements) {
        output_color[i] = multiply(incident_color[i], transmittance[i]);
    }
}
