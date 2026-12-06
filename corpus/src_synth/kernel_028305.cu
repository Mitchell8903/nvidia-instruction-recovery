// task: Apply 40-channel Mel filter bank to double power spectrum
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input power spectrum (double*), out: output Mel filter bank (double*)
// bounds: in must be of size gridDim.x * blockDim.x, out must be of size 40
// launch: 1D launch with gridDim.x = number of channels, blockDim.x = number of elements per channel
extern "C" __global__ void kernel_entry(double* in, double* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 40) {
        double mel_filter_bank[40] = { /* precomputed Mel filter bank coefficients */ };
        
        double sum = 0.0;
        for (int i = 0; i < 1024; ++i) {
            sum += in[idx * 1024 + i] * mel_filter_bank[i];
        }
        
        out[idx] = sum;
    }
}
