// task: Apply a high-pass filter to MS spectra to remove baseline (float, FFT)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input MS spectrum data, float* [in]
//         out_data: output MS spectrum data, float* [out]
//         n_points: number of points in the spectrum, int [in]
// bounds: n_points > 0
// launch: grid stride loop, each thread processes one point

__device__ void high_pass_filter(float *data, int index, int size) {
    if (index == 0 || index == size - 1) {
        data[index] = 0;
    } else {
        data[index] -= ((data[index - 1] + data[index + 1]) / 2.0f);
    }
}

extern "C" __global__ void kernel_entry(float *in_data, float *out_data, int n_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_points) {
        high_pass_filter(out_data, idx, n_points); // WAW race introduced here
    }
}
