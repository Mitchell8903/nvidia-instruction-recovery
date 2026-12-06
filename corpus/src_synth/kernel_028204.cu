// task: Single-frame 1024-point real-to-complex FFT (half) with explicit shared memory stages
// injection_type: safe

#include <cuda_runtime.h>

// args:   input real data, output complex data
// bounds: input size is 1024, output size is 512
// launch: grid size (1, 1), block size (512, 1)

__device__ __forceinline__ float fast_atan2(float y, float x) {
    return atan2(y, x);
}

extern "C" __global__ void kernel_entry(float *input, float *output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    extern __shared__ float shared[];

    if (gid < 512) {
        shared[tid] = input[gid];
        __syncthreads();
    }

    int k = 0;
    while (k < 9) {
        int step = 1 << k;
        int i = tid * 2 * step;

        if (i + step < 512) {
            float temp_re = shared[i] - shared[i + step];
            float temp_im = shared[i + 512] + shared[i + 512 + step];

            float ang = fast_atan2(temp_im, temp_re);
            float cos_val = cos(ang);
            float sin_val = sin(ang);

            shared[i] = temp_re * cos_val - temp_im * sin_val;
            shared[i + 512] = temp_re * sin_val + temp_im * cos_val;

            __syncthreads();
        }

        k++;
    }

    if (gid < 512) {
        output[gid] = shared[tid];
    }
}
