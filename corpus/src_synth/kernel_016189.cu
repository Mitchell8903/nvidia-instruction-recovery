// task: Apply a 3D mask to zero out values outside a specific region of interest (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input float array, mask: 3D binary mask, output: output float array
// bounds: data dimensions are [W][H][D], mask dimensions match data dimensions
// launch: grid stride loop over the entire dataset

__device__ void apply_mask(float *data, const int *mask, float *output, int W, int H, int D) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) + 
                   (blockIdx.y * blockDim.y + threadIdx.y) * W +
                   (blockIdx.z * blockDim.z + threadIdx.z) * W * H;
    
    if (idx < W * H * D) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        output[idx] = mask[idx] ? data[idx] : 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float *data, const int *mask, float *output, int W, int H, int D) {
    apply_mask(data, mask, output, W, H, D);
}
