// task: Batched 1D FFT of multiple seismic traces, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* input_trace - input seismic trace data in global memory
// bounds: input_trace is a pointer to an array of length N * batch_size, where N is the number of samples per trace and batch_size is the number of traces
// launch: grid size (1, 1, 1), block size (block_size, 1, 1)
extern "C" __global__ void kernel_entry(float* input_trace, int N, int batch_size) {
    __shared__ float shared_mem[256];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < N * batch_size) {
        shared_mem[threadIdx.x] = input_trace[global_idx];
        // Removed the synchronization barrier here to introduce a race condition
        // __syncthreads();

        // Perform FFT on the shared memory
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            int idx = threadIdx.x;
            if (idx < stride) {
                float even = shared_mem[idx];
                float odd = shared_mem[idx + stride];
                shared_mem[idx] = even + odd * cosf(2 * M_PI * idx / (2 * stride));
                shared_mem[idx + stride] = even - odd * sinf(2 * M_PI * idx / (2 * stride));
            }
            __syncthreads();
        }

        input_trace[global_idx] = shared_mem[threadIdx.x];
    }
}
