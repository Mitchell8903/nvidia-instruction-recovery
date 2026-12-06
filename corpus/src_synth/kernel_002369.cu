// task: Perform in-place 1D Radix-4 IFFT for bfloat162 data using shared memory for intermediate stages
// injection_type: safe

#include <cuda_runtime.h>

#define PI 3.14159265358979323846f

// args:   in_data (input bfloat162 data), out_data (output bfloat162 data), N (length of the IFFT)
// bounds: N is a power of 4
// launch: grid size: (N/1024, 1, 1); block size: (1024, 1, 1)

__device__ __forceinline__ void bfloat16_to_float(float &f, const char *b) {
    float h = *reinterpret_cast<const short*>(b);
    f = static_cast<float>(h) / 257.0f;
}

__device__ __forceinline__ void float_to_bfloat16(char *b, float f) {
    int i = static_cast<int>(f * 257.0f + 0.5f);
    short h = static_cast<short>(i & 0xFFFF);
    *reinterpret_cast<short*>(b) = h;
}

__device__ __forceinline__ float cmul(float a, float b, float c, float d) {
    return a * c - b * d;
}

__device__ __forceinline__ void cadd(float &a, float &b, float c, float d) {
    a += c;
    b += d;
}

extern "C" __global__ void kernel_entry(char *in_data, char *out_data, int N) {
    __shared__ float shared[1024];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N / 2) return;

    bfloat16_to_float(shared[tid], in_data + idx * 8);
    bfloat16_to_float(shared[tid + blockDim.x], in_data + (idx + N / 4) * 8);

    __syncthreads();

    for (int s = blockDim.x; s > 0; s >>= 2) {
        int j = tid & (s - 1);
        if (j == 0) {
            cadd(shared[tid], shared[tid + s / 4], -0.707f * sin(PI * j / s), 0.707f * cos(PI * j / s));
        } else {
            float x = cmul(shared[tid + s / 2], -0.707f * sin(PI * j / s), shared[tid + s / 4], 0.707f * cos(PI * j / s));
            cadd(shared[tid], shared[tid + s / 2], x, shared[tid + s]);
        }
        __syncthreads();
    }

    float_to_bfloat16(out_data + idx * 8, shared[tid]);

    if (idx < N / 4) {
        bfloat16_to_float(shared[tid], in_data + (idx + N / 2) * 8);
        bfloat16_to_float(shared[tid + blockDim.x], in_data + (idx + 3 * N / 4) * 8);

        __syncthreads();

        for (int s = blockDim.x; s > 0; s >>= 2) {
            int j = tid & (s - 1);
            if (j == 0) {
                cadd(shared[tid], shared[tid + s / 4], -0.707f * sin(PI * j / s), 0.707f * cos(PI * j / s));
            } else {
                float x = cmul(shared[tid + s / 2], -0.707f * sin(PI * j / s), shared[tid + s / 4], 0.707f * cos(PI * j / s));
                cadd(shared[tid], shared[tid + s / 2], x, shared[tid + s]);
            }
            __syncthreads();
        }

        float_to_bfloat16(out_data + (idx + N / 2) * 8, shared[tid]);

        bfloat16_to_float(shared[tid], in_data + (idx + N / 4) * 8);
        bfloat16_to_float(shared[tid + blockDim.x], in_data + (idx + 3 * N / 4) * 8);

        __syncthreads();

        for (int s = blockDim.x; s > 0; s >>= 2) {
            int j = tid & (s - 1);
            if (j == 0) {
                cadd(shared[tid], shared[tid + s / 4], -0.707f * sin(PI * j / s), 0.707f * cos(PI * j / s));
            } else {
                float x = cmul(shared[tid + s / 2], -0.707f * sin(PI * j / s), shared[tid + s / 4], 0.707f * cos(PI * j / s));
                cadd(shared[tid], shared[tid + s / 2], x, shared[tid + s]);
            }
            __syncthreads();
        }

        float_to_bfloat16(out_data + (idx + N / 4) * 8, shared[tid]);

        bfloat16_to_float(shared[tid], in_data + (idx + 3 * N / 4) * 8);
        bfloat16_to_float(shared[tid + blockDim.x], in_data + idx * 8);

        __syncthreads();

        for (int s = blockDim.x; s > 0; s >>= 2) {
            int j = tid & (s - 1);
            if (j == 0) {
                cadd(shared[tid], shared[tid + s / 4], -0.707f * sin(PI * j / s), 0.707f * cos(PI * j / s));
            } else {
                float x = cmul(shared[tid + s / 2], -0.707f * sin(PI * j / s), shared[tid + s / 4], 0.707f * cos(PI * j / s));
                cadd(shared[tid], shared[tid + s / 2], x, shared[tid + s]);
            }
            __syncthreads();
        }

        float_to_bfloat16(out_data + (idx + 3 * N / 4) * 8, shared[tid]);
    }
}
