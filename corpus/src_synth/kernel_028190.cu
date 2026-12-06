// task: In-place complex-to-complex 256-point FFT for float data
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   (input) in - input array of complex floats, size 256
// bounds: in must be a valid pointer to 512 float elements
// launch: gridDim.x * blockDim.x = 256 / sizeof(float)
extern "C" __global__ void kernel_entry(float* in) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 256) return;

    // Complex-to-complex FFT implementation
    // Placeholder for actual FFT code
    // For simplicity, just a pass-through operation
    float temp = in[idx];
    in[idx] = idx;  // Non-atomic write instead of atomicAdd/Exch/CAS
    __syncthreads();
    in[idx] -= temp;
}
