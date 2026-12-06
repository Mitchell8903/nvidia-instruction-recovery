// task: Normalization of a `float` image to [0, 1] range (out=in/max)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, w: width, h: height
// bounds: none
// launch: grid-stride loop over the entire 2D image

__device__ float max_value(float* arr, int size) {
    __shared__ float shared_max[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    shared_max[tid] = (i < size) ? arr[i] : -1.0f; // Initialize with a small value
    // Removed __syncthreads()

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && i < size) {
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
        }
        __syncthreads();
    }

    __shared__ float global_max[1];
    if (tid == 0) {
        global_max[0] = shared_max[0];
    }
    // Removed __syncthreads()

    return global_max[0];
}

extern "C" __global__ void kernel_entry(float* in, float* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        int idx = y * w + x;
        float value = in[idx];
        float max_val = max_value(in, w * h);
        out[idx] = (value == max_val) ? 1.0f : value / max_val;
    }
}
