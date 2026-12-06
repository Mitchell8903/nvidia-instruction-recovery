// task: Simulate the effect of public awareness campaigns on driving behavior (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *out, float *in, float campaign_effect, int num_vehicles
// bounds: out has at least num_vehicles elements; in has at least num_vehicles elements; campaign_effect is a valid float
// launch: grid-stride loop over num_vehicles

extern "C" __global__ void kernel_entry(float *out, float *in, float campaign_effect, int num_vehicles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_vehicles) {
        return;
    }
    
    // Removed the synchronization barrier here
    out[idx] = in[idx] * (1.0f + campaign_effect);
    __syncthreads();  // Added back the synchronization barrier at the end of the function
}
