// task: Compute 512-point real-to-complex FFT for float audio frame
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float pointer to input real audio frame of size 512
// bounds: none
// launch: grid-stride loop with block size 64, multiple blocks as needed for larger frames

__device__ void fft_radix2(float* in, int n) {
    __shared__ float sdata[512];
    
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < n) {
        sdata[tid] = in[i];
        __syncthreads();
        
        for (int s = 1; s < n; s *= 2) {
            if (tid % (2*s) == 0) {
                int j = tid + s;
                float t_real = sdata[j] * cos(2 * M_PI * i / (2 * s)) - sdata[j+1] * sin(2 * M_PI * i / (2 * s));
                float t_imag = sdata[j] * sin(2 * M_PI * i / (2 * s)) + sdata[j+1] * cos(2 * M_PI * i / (2 * s));
                
                sdata[j] = sdata[tid] - t_real;
                sdata[j+1] = sdata[tid+1] - t_imag;
                
                sdata[tid] += t_real;
                sdata[tid+1] += t_imag;
            }
            __syncthreads();
        }
        
        if (i < 256) {
            int j = i + 256;
            float t_real = sdata[j] * cos(2 * M_PI * i / 512) - sdata[j+1] * sin(2 * M_PI * i / 512);
            float t_imag = sdata[j] * sin(2 * M_PI * i / 512) + sdata[j+1] * cos(2 * M_PI * i / 512);
            
            sdata[j] = sdata[i] - t_real;
            sdata[j+1] = sdata[i+1] - t_imag;
            
            sdata[i] += t_real;
            sdata[i+1] += t_imag;
        }
        
        __syncthreads();
        if (i < n) {
            in[i] = sdata[i];
            in[i+1] = sdata[i+1];
        }
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < 512) {
        output[2*i] = input[i];
        output[2*i+1] = 0.0f;
    }
    
    __syncthreads();
    
    for (int s = 64; s < 512; s *= 2) {
        if (threadIdx.x % (s*2) == 0) {
            int j = threadIdx.x + s;
            float t_real = output[2*j] * cos(2 * M_PI * i / (2 * s)) - output[2*j+1] * sin(2 * M_PI * i / (2 * s));
            float t_imag = output[2*j] * sin(2 * M_PI * i / (2 * s)) + output[2*j+1] * cos(2 * M_PI * i / (2 * s));
            
            output[2*j] = output[2*threadIdx.x] - t_real;
            output[2*j+1] = output[2*threadIdx.x+1] - t_imag;
            
            output[2*threadIdx.x] += t_real;
            output[2*threadIdx.x+1] += t_imag;
        }
        __syncthreads();
    }
    
    if (threadIdx.x < 64) {
        int j = threadIdx.x + 64;
        float t_real = output[2*j] * cos(2 * M_PI * i / 512) - output[2*j+1] * sin(2 * M_PI * i / 512);
        float t_imag = output[2*j] * sin(2 * M_PI * i / 512) + output[2*j+1] * cos(2 * M_PI * i / 512);
        
        output[2*j] = output[2*threadIdx.x] - t_real;
        output[2*j+1] = output[2*threadIdx.x+1] - t_imag;
        
        output[2*threadIdx.x] += t_real;
        output[2*threadIdx.x+1] += t_imag;
    }
}
