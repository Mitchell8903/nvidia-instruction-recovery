// task: SART backprojection, float, with detector blur model deconvolution
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_detector[] - input detector data (float)
//         d_projection[] - input projection data (float)
//         d_backprojected[] - output backprojected image (float)
// bounds: 0 <= i < detector_size, 0 <= j < projection_count
// launch: gridDim.x * blockDim.x >= projection_count

__device__ float blur_model(float x) {
    return exp(-x * x); // Example blur model
}

extern "C" __global__ void kernel_entry(float* d_detector, float* d_projection, float* d_backprojected, int detector_size, int projection_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= projection_count) return;

    float sum = 0.0f;
    for (long long j = 0; j <= detector_size; ++j) { // Shifted read index by +1
        int index = i * detector_size + j;
        sum += d_detector[j] * blur_model(d_projection[index]);
    }
    __syncthreads();

    // Write backprojected value
    int idx = i / blockDim.x * blockDim.y + threadIdx.y;
    if (idx < projection_count) {
        d_backprojected[idx] = sum;
    }
}
