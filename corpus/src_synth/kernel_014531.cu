// task: Compute root mean square of 1D wavelet coefficients per subband (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input float array of wavelet coefficients
//         subbands - int number of subbands
//         stride - long long stride between elements in data
// bounds: data is at least (subbands * stride) elements long
// launch: gridDim.x = ceil(subbands / blockDim.x)
extern "C" __global__ void kernel_entry(float* data, int subbands, long long stride) {
    const int subband = blockIdx.x * blockDim.x + threadIdx.x;
    if (subband >= subbands) return;

    float sum = 0.0f;
    for (long long i = 0; i < stride; ++i) {
        const long long index = subband * stride + i;
        sum += data[index] * data[index];
    }
    
    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    if (tid < blockDim.x / 2) {
        shared_sum[tid] = sum;
        sum = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 4; s > 0; s >>= 1) {
        if (tid < s) sum += shared_sum[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        float rms = sqrtf(sum / stride);
        // Injecting oob_write vulnerability
        data[subband * stride + 1] = rms; // Out-of-bounds write
    }
}
