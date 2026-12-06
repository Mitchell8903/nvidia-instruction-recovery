// task: Implement a simple Vocoder synthesis stage (modulate carrier bands with analysis envelopes) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* carrier, float* envelope, float* output, int num_samples) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= num_samples) {
        return;
    }
    
    output[index] = carrier[index] * envelope[index];  // Removed atomic and serialisation logic
}
