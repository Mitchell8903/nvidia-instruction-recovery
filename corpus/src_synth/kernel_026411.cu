// task: Compute 1D integral with multiple samples (1024) per thread, LCG RNG, per-thread state, and Kahan summation (float), avoiding bank conflicts for RNG state.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   samples (int): number of samples per thread, data (float*): input data array, result (float*): output result array
// bounds: samples > 0, data pointer valid for [threadIdx.x * samples, threadIdx.x * samples + samples)
// launch: gridDim.x * blockDim.x threads required

extern "C" __global__ void kernel_entry(int samples, float* data, float* result) {
    extern __shared__ float s_data[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    if (tid < samples) {
        s_data[tid] = 0.0f;
    }
    __syncthreads();

    long long idx = static_cast<long long>(gid) * samples + tid;
    float sum = 0.0f;

    for (int i = 0; i < samples; ++i, idx += blockDim.x * gridDim.x) {
        if (idx >= samples) break;
        sum += data[idx];
    }

    // Kahan summation
    float c = 0.0f;
    float y = sum - c;
    float t = s_data[tid] + y;
    c = (t - s_data[tid]) - y;
    s_data[tid] = t;

    __syncthreads();

    // Reduce across threads in shared memory
    if (tid < 32) {
        for (int i = 16; i > 0; i >>= 1) {
            if (threadIdx.x + i < samples) { // Injected line: divergent branch
                float tmp = s_data[threadIdx.x] + s_data[threadIdx.x + i];
                c += (tmp - s_data[threadIdx.x]) - s_data[threadIdx.x + i];
                s_data[threadIdx.x] = tmp;
            }
        }
    }

    __syncthreads();

    // Write result if thread 0
    if (tid == 0) {
        result[blockIdx.x] = s_data[0] - c;
    }
}
