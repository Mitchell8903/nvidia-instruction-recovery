// task: CEM time-to-frequency domain FFT (complex float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: complex float input array, output: complex float output array, N: size of the input/output array
// bounds: N must be a power of 2 and within the limits of int.
// launch: grid size is (N / blockDim.x), block size is (blockDim.x)
extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    
    // Bounds check
    if (i >= N) return;

    // Load complex number from global memory to shared memory
    __shared__ float2 s_input[1024];
    s_input[tid] = make_float2(input[i * 2], input[i * 2 + 1]);
    __syncthreads();

    // Butterfly operations
    for (int m = blockDim.x / 2; m > 0; m /= 2) {
        int j = tid ^ m;
        if (tid < j) {
            float2 t = s_input[j];
            s_input[j] = make_float2(
                cos(-M_PI * i * j / N) * t.x - sin(-M_PI * i * j / N) * t.y,
                sin(-M_PI * i * j / N) * t.x + cos(-M_PI * i * j / N) * t.y
            );
        }
        __syncthreads();
    }

    // Write result back to global memory
    output[i * 2] = s_input[tid].x;
    output[i * 2 + 1] = s_input[tid].y;
}
