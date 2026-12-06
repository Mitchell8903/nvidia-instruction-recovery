// task: 3D forward Haar DWT Y-slice processing (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_in: input data, d_out: output data, w: width, h: height, d: depth
// bounds: 0 <= x < w, 0 <= y < h, 0 <= z < d
// launch: (w / 2) * (h / 2) * (d / 2), (2, 2, 2)

extern "C" __global__ void kernel_entry(float* d_in, float* d_out, int w, int h, int d) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < w / 2 && y < h / 2 && z < d / 2) {
        float* in = &d_in[(z * h + y) * w + x];
        float* out = &d_out[(z * h + y) * (w / 2) + x];

        __syncthreads(); // Remove this synchronization barrier

        out[0] = (*in + *(in + w)) / sqrt(2.0f);
        out[1] = (*in - *(in + w)) / sqrt(2.0f);
    }
}
