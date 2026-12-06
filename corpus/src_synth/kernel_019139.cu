// task: Fused update of flow and confidence map (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_flow: [in] float* - Input flow map
//         output_flow: [out] float* - Output flow map
//         conf_map: [in/out] float* - Confidence map, updated in-place
// bounds: 0 <= i < gridDim.x * blockDim.x
// launch: Grid-stride loop across the entire device

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(
    const float* input_flow, 
    float* output_flow, 
    float* conf_map
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        float current_conf = conf_map[idx];
        __syncthreads(); // Remove this synchronization barrier
        float updated_conf = sigmoid(current_conf);
        
        conf_map[idx] = updated_conf;
        output_flow[idx] += input_flow[idx] * (updated_conf - current_conf);
    }
}
