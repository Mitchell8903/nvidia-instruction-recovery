// task: In-place Hanning window on double audio frame
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double hanning_window(double x) {
    return 0.5 * (1.0 - cos(2.0 * M_PI * x));
}

extern "C" __global__ void kernel_entry(
    double* audio_frame, int frame_size)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < frame_size) {
        double window_value = hanning_window(idx / static_cast<double>(frame_size - 1));
        if (threadIdx.x % 2 == 0) {
            audio_frame[idx] *= window_value;
            __syncthreads(); // Barrier divergence here
        }
    }
}
