// task: 3D inverse Db4 DWT Z-slice processing (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input data, out: output data, width: image width, height: image height, depth: number of slices
// bounds: width > 0, height > 0, depth > 0
// launch: 1D grid with block size (width / 4) * (height / 4) * (depth / 4)

__device__ float db4_filter(float x) {
    const float c = 0.292893f;
    const float s = 0.707107f;
    return x > 0 ? c + s * x : c - s * x;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    int z = idx / (width * height);
    int y = (idx / width) % height;
    int x = idx % width;

    float v0 = in[z * width * height + y * width + x];
    float v1 = in[z * width * height + y * width + x + 1];
    float v2 = in[z * width * height + y * height + x];
    float v3 = in[z * width * height + y * height + x + 1];

    if (threadIdx.x < width) {
        out[z * width * height + y * width + x] = db4_filter(v0) + db4_filter(v1);
    }

    if (threadIdx.x < height) {
        out[z * width * height + y * width + x + 1] = db4_filter(v2) + db4_filter(v3);
    }
}
